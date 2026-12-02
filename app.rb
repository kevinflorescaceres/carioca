# frozen_string_literal: true

require 'json'
require 'net/http'
require 'securerandom'
require 'time'
require 'uri'
require 'fileutils'
require 'digest'
require 'logger'
require 'bcrypt'
require 'dotenv/load'
require 'sinatra'
require 'omniauth'
require 'omniauth-google-oauth2'

require_relative 'config/database'
require_relative 'app/models'
require_relative 'lib/card_scoring'
require_relative 'lib/card_recognizer'

session_secret = ENV['SESSION_SECRET'].to_s
if session_secret.bytesize < 64
  seed = session_secret.empty? ? 'carioca_dev_secret' : session_secret
  session_secret = Digest::SHA512.hexdigest(seed)
end
use Rack::Session::Cookie, secret: session_secret
use OmniAuth::Builder do
  if ENV['GOOGLE_CLIENT_ID'] && ENV['GOOGLE_CLIENT_SECRET']
    provider :google_oauth2, ENV['GOOGLE_CLIENT_ID'], ENV['GOOGLE_CLIENT_SECRET'], {
      scope: 'email,profile',
      prompt: 'select_account'
    }
  end
end

set :bind, '0.0.0.0'
set :public_folder, File.join(__dir__, 'app/public')
set :views, File.join(__dir__, 'app/views')
# Allow local and ngrok hostnames in local testing (Sinatra 4 host authorization).
configure :development do
  # In Sinatra 4.x development, allow external hostnames (e.g. ngrok) for local testing.
  set :host_authorization, { permitted_hosts: [] }
end

DEFAULT_ROUNDS = [
  'dos trios',
  'un trio y una escala',
  'dos escalas',
  'tres trios',
  'dos trios y una escala',
  'dos escalas y un trio',
  'tres escalas',
  'escala sucia',
  'escala real'
].freeze

OPTIONAL_ROUNDS = ['cuatro trios'].freeze

SLUG_ANIMALS = %w[
  gato perro zorro puma lince rana pato mono oso
  topo llama burro foca koala panda tigre vaca
  toro cisne pulpo cobra nutria
].freeze

SLUG_WORDS = %w[
  coco mango luna sol menta kiwi lima pan miel nube
  mate rayo flor brisa taco queso palta uva
  mora pera pina hoja roca rio mar cafe
  canela melon oliva
].freeze

TITLE_API_THEMES = [
  { meaning: 'juego', topics: 'cartas,suerte,fiesta' },
  { meaning: 'fiesta', topics: 'juego,risa,mesa' },
  { meaning: 'suerte', topics: 'juego,cartas,azar' },
  { meaning: 'risa', topics: 'fiesta,juego,amigos' }
].freeze

TITLE_API_PATTERNS = [
  'Mesa de %{word}',
  'Noche de %{word}',
  'Partida de %{word}',
  'Ronda con %{word}',
  'Duelo de %{word}',
  'Carioca de %{word}'
].freeze

before do
  pass if request.path_info.start_with?('/uploads/') || request.path_info == '/up'

  Game.where(user_id: nil).where { guest_expires_at <= Time.now }.delete
  session.delete('round_wizards')
end

helpers do
  def now
    Time.now
  end

  def current_user
    return nil unless session[:user_id]

    @current_user ||= User[session[:user_id]]
  end

  def require_auth!
    redirect '/login' unless current_user
  end

  def parse_rules(params)
    {
      monkey_mode: params['monkey_mode'] || 'value',
      ace_points: params['ace_points'].to_i,
      joker_points: params['joker_points'].to_i
    }
  end

  def selected_rounds(params)
    rounds = params.fetch('rounds', [])
    rounds = [rounds] if rounds.is_a?(String)
    rounds
  end

  def game_scope
    current_user ? Game.where(user_id: current_user.id) : Game.where(user_id: nil)
  end

  def game_path(game)
    "/games/#{game.public_slug || game.id}"
  end

  def find_game!(token)
    game = game_scope.where(public_slug: token.to_s).first
    game ||= game_scope.where(id: token.to_i).first if token.to_s.match?(/\A\d+\z/)
    halt 404, 'Partida no encontrada' unless game
    game
  end

  def random_game_slug
    [
      SLUG_ANIMALS.sample,
      SLUG_WORDS.sample,
      SLUG_WORDS.sample
    ].join('-')
  end

  def unique_game_slug
    loop do
      slug = random_game_slug
      return slug unless Game.where(public_slug: slug).first
    end
  end

  def datamuse_title_words
    theme = TITLE_API_THEMES.sample
    uri = URI('https://api.datamuse.com/words')
    uri.query = URI.encode_www_form(
      ml: theme[:meaning],
      topics: theme[:topics],
      v: 'es',
      max: 80
    )

    response = Net::HTTP.start(uri.host, uri.port, use_ssl: true, open_timeout: 2, read_timeout: 2) do |http|
      http.get(uri)
    end
    return [] unless response.is_a?(Net::HTTPSuccess)

    JSON.parse(response.body).filter_map do |item|
      word = item['word'].to_s.strip.downcase
      next if word.empty? || word.length > 22 || word.match?(/[0-9_]/)
      next unless word.match?(/\A[\p{L} -]+\z/)

      word
    end.uniq
  rescue StandardError => e
    logger.warn "Datamuse title lookup failed: #{e.class}: #{e.message}"
    []
  end

  def random_api_game_title
    word = datamuse_title_words.sample
    return nil unless word

    format(TITLE_API_PATTERNS.sample, word: word)
  end

  # Hand photos live under app/public/uploads but are never served as static files (see static!
  # below): players reach them through their game (/games/:id/photos/:file), admins through
  # /uploads/:game_id/:file. They are only stored when the game has photo_consent.
  def static!(options = {})
    return if request.path_info.start_with?('/uploads/')

    super
  end

  def admin?
    return false unless current_user

    ENV.fetch('ADMIN_EMAILS', '').split(',').map { |e| e.strip.downcase }.include?(current_user.email.to_s.downcase)
  end

  def require_admin!
    halt 404 unless admin?
  end

  def upload_absolute_path(photo_path)
    File.join(settings.public_folder, photo_path.to_s.sub(%r{^/}, ''))
  end

  def game_photo_url(game, photo_path)
    return nil if photo_path.to_s.empty?

    "#{game_path(game)}/photos/#{File.basename(photo_path)}"
  end

  def send_upload(game_id, file)
    halt 404 unless file.to_s.match?(/\A[\w.-]+\z/)

    path = upload_absolute_path("/uploads/#{game_id.to_i}/#{file}")
    halt 404 unless File.file?(path)
    cache_control :private, max_age: 3600
    send_file path
  end

  def store_photo(upload, game_id, round_number, player_position)
    return nil unless upload && upload[:tempfile]

    ext = File.extname(upload[:filename].to_s)
    ext = '.jpg' if ext.empty?
    folder = File.join(settings.public_folder, 'uploads', game_id.to_s)
    FileUtils.mkdir_p(folder)
    name = "r#{round_number}_p#{player_position}_#{SecureRandom.hex(4)}#{ext}"
    path = File.join(folder, name)
    File.binwrite(path, upload[:tempfile].read)
    "/uploads/#{game_id}/#{name}"
  end

  # Stores the photo only when the game opted in. Returns nil otherwise: callers analyze the
  # upload's temp file, which Rack deletes after the request.
  def store_photo_with_consent(game, upload, round_number, player_position)
    return nil unless game.photo_consent

    store_photo(upload, game.id, round_number, player_position)
  end

  # Revoking consent deletes the photos already stored for the game. The rounds and training
  # samples stay, without image.
  def delete_game_photos!(game)
    round_ids = game.rounds_dataset.select(:id)
    scores = RoundScore.where(round_id: round_ids).exclude(hand_photo_path: nil)
    samples = CardTrainingSample.where(game_id: game.id).exclude(image_path: nil)
    paths = scores.select_map(:hand_photo_path) + samples.select_map(:image_path)

    wizard = game_round_wizard(game.id)
    if wizard && wizard['pending_photo']
      paths += wizard['pending_photo'].values.map { |p| p['photo_path'] }.compact
      wizard['pending_photo'].each_value { |p| p['photo_path'] = nil }
      set_game_round_wizard(game.id, wizard)
    end

    paths.uniq.each { |p| FileUtils.rm_f(upload_absolute_path(p)) }
    scores.update(hand_photo_path: nil, updated_at: now)
    samples.update(image_path: nil, updated_at: now)
    folder = File.join(settings.public_folder, 'uploads', game.id.to_s)
    Dir.rmdir(folder) if Dir.exist?(folder) && Dir.empty?(folder)
  end

  def detect_cards_from_inputs(game:, round_number:, player_position:, photo_upload:, manual_cards_text:)
    manual_cards = CardScoring.parse_cards(manual_cards_text)
    if manual_cards.any?
      return {
        cards: manual_cards,
        source: 'manual',
        error: nil,
        raw_text: manual_cards_text.to_s.strip,
        photo_path: store_photo_with_consent(game, photo_upload, round_number, player_position),
        overall_confidence: 1.0,
        card_confidences: Array.new(manual_cards.size, 1.0),
        needs_confirmation: false,
        low_confidence_reason: nil,
        debug_artifacts: JSON.generate({ mode: 'manual' }),
        cards_detected: manual_cards.map { |r| { 'bbox' => nil, 'rank' => r, 'rank_conf' => 1.0, 'card_conf' => 1.0 } },
        stage_used: 'manual',
        model_version: 'manual',
        stable_frames: 1,
        latency_ms: 0,
        n_cards_expected: manual_cards.size,
        n_cards_pred: manual_cards.size,
        per_card_conf: Array.new(manual_cards.size, 1.0)
      }
    end

    has_photo = photo_upload && photo_upload[:tempfile]
    return {
      cards: [],
      source: nil,
      error: 'No se recibió imagen',
      raw_text: nil,
      photo_path: nil,
      overall_confidence: 0.0,
      card_confidences: [],
      needs_confirmation: true,
      low_confidence_reason: 'No hay imagen para analizar',
      debug_artifacts: JSON.generate({}),
      cards_detected: [],
      stage_used: 'input_error',
      model_version: 'opencv+tesseract-v1',
      stable_frames: 0,
      latency_ms: 0,
      n_cards_expected: nil,
      n_cards_pred: 0,
      per_card_conf: []
    } unless has_photo

    photo_path = store_photo_with_consent(game, photo_upload, round_number, player_position)
    analysis_path = photo_path ? upload_absolute_path(photo_path) : photo_upload[:tempfile].path
    recognition = CardRecognizer.from_image(analysis_path)
    {
      cards: recognition.cards,
      source: recognition.source,
      error: recognition.error,
      raw_text: recognition.raw_text_summary,
      photo_path: photo_path,
      overall_confidence: recognition.overall_confidence,
      card_confidences: recognition.card_confidences,
      needs_confirmation: recognition.needs_confirmation,
      low_confidence_reason: recognition.low_confidence_reason,
      debug_artifacts: recognition.debug_artifacts,
      cards_detected: recognition.cards_detected,
      stage_used: recognition.stage_used,
      model_version: recognition.model_version,
      stable_frames: recognition.stable_frames,
      latency_ms: recognition.latency_ms,
      n_cards_expected: recognition.n_cards_expected,
      n_cards_pred: recognition.n_cards_pred,
      per_card_conf: recognition.per_card_conf
    }
  end

  def game_round_wizard(game_id)
    state = RoundWizardState.where(game_id: game_id).first
    return nil unless state

    JSON.parse(state.payload_json)
  rescue JSON::ParserError
    nil
  end

  def set_game_round_wizard(game_id, payload)
    state = RoundWizardState.where(game_id: game_id).first
    if state
      state.update(payload_json: JSON.generate(payload), updated_at: now)
    else
      RoundWizardState.create(
        game_id: game_id,
        payload_json: JSON.generate(payload),
        created_at: now,
        updated_at: now
      )
    end
  end

  def clear_game_round_wizard(game_id)
    RoundWizardState.where(game_id: game_id).delete
  end

  def ensure_round_allowed!(game)
    halt 422, 'La partida está finalizada y no acepta más rondas.' if game.status == 'finished'
  end

  def next_round_plan(game)
    rounds = game.rounds_dataset.order(:round_number).all
    templates = JSON.parse(game.round_templates_json)
    used_count = rounds.size
    round_number = used_count + 1

    if used_count < templates.size
      {
        base_round: true,
        round_number: round_number,
        round_type: templates[used_count],
        can_choose_extra: false,
        next_type_after: templates[used_count + 1]
      }
    else
      {
        base_round: false,
        round_number: round_number,
        round_type: nil,
        can_choose_extra: true,
        next_type_after: nil
      }
    end
  end

  def player_previous_accumulated(game, player_position)
    game.rounds_dataset.order(:round_number).all.sum do |r|
      r.round_scores_dataset.where(player_position: player_position).first&.points.to_i
    end
  end

  def recalculated_scoreboard(game, players)
    totals = players.each_with_object({}) { |player, memo| memo[player.position] = 0 }
    by_round = {}

    game.rounds_dataset.order(:round_number).all.each do |round|
      by_round[round.id] = {}
      round.round_scores_dataset.all.each do |score|
        totals[score.player_position] ||= 0
        totals[score.player_position] += score.points.to_i
        by_round[round.id][score.player_position] = totals[score.player_position]
      end
    end

    { totals: totals, by_round: by_round }
  end

  def repair_accumulated_scores!(game, players)
    scoreboard = recalculated_scoreboard(game, players)

    game.rounds_dataset.order(:round_number).all.each do |round|
      round.round_scores_dataset.all.each do |score|
        expected = scoreboard[:by_round].dig(round.id, score.player_position)
        next unless expected && score.accumulated_points != expected

        score.update(accumulated_points: expected, updated_at: now)
      end
    end

    scoreboard
  end

  def game_leaderboard(game, players)
    totals = @scoreboard ? @scoreboard[:totals] : recalculated_scoreboard(game, players)[:totals]

    players.map do |player|
      { player: player, score: totals[player.position].to_i }
    end.sort_by { |entry| [entry[:score], entry[:player].position] }
  end

  def current_wizard_player(players, wizard)
    position = wizard['current_player_position'].to_i
    players.find { |p| p.position == position }
  end

  def log_player_analysis(game_id:, round_number:, player_position:, detection:, elapsed_ms:)
    log_dir = File.join(settings.root, 'log')
    FileUtils.mkdir_p(log_dir)
    analysis_logger = Logger.new(File.join(log_dir, 'ocr_analysis.log'))
    payload = {
      ts: Time.now.utc.iso8601,
      event: 'player_analysis',
      game_id: game_id,
      round_number: round_number,
      player_position: player_position,
      image_id: File.basename(detection[:photo_path].to_s),
      source: detection[:source],
      stage_used: detection[:stage_used],
      model_version: detection[:model_version],
      n_cards_expected: detection[:n_cards_expected],
      n_cards_pred: detection[:n_cards_pred] || Array(detection[:cards]).size,
      cards: Array(detection[:cards]),
      per_card_conf: detection[:per_card_conf] || detection[:card_confidences] || [],
      frame_confidence: detection[:overall_confidence],
      stable_frames: detection[:stable_frames] || 1,
      latency_ms: detection[:latency_ms] || elapsed_ms,
      total_ms: elapsed_ms,
      needs_confirmation: detection[:needs_confirmation],
      error: detection[:error],
      raw: detection[:raw_text].to_s[0, 180]
    }
    analysis_logger.info(payload.to_json)
  end

  def compact_session_debug(detection)
    fetch = lambda do |key|
      detection[key] || detection[key.to_s]
    end
    {
      stage_used: fetch.call(:stage_used),
      model_version: fetch.call(:model_version),
      latency_ms: fetch.call(:latency_ms),
      stable_frames: fetch.call(:stable_frames),
      n_cards_expected: fetch.call(:n_cards_expected),
      n_cards_pred: fetch.call(:n_cards_pred)
    }
  end

  def record_card_training_sample(game:, round:, round_score:, player_position:, rdata:)
    return unless %w[photo scanner].include?(rdata['entry_mode'])

    # Without photo consent the sample has no image (image_path NULL) but still records the
    # confirmed vs predicted cards, which measure the model in production.
    CardTrainingSample.create(
      game_id: game.id,
      round_id: round.id,
      round_score_id: round_score.id,
      round_number: round.round_number,
      round_type: round.round_type,
      player_position: player_position,
      image_path: rdata['photo_path'].to_s.empty? ? nil : rdata['photo_path'],
      confirmed_cards_json: JSON.generate(Array(rdata['cards'])),
      predicted_cards_json: JSON.generate(Array(rdata['predicted_cards'])),
      entry_mode: rdata['entry_mode'],
      recognition_source: rdata['source'],
      recognition_stage: rdata['stage_used'],
      model_version: rdata['model_version'],
      overall_confidence: rdata['overall_confidence'],
      notes: rdata['error'],
      created_at: now,
      updated_at: now
    )
  end
end

# Health check for kamal-proxy: no database, no session work
get '/up' do
  'ok'
end

get '/' do
  erb :home
end

get '/signup' do
  erb :signup
end

post '/signup' do
  email = params['email'].to_s.strip.downcase
  halt 400, 'Email requerido' if email.empty?

  user = User.new(
    name: params['name'].to_s.strip,
    email: email,
    password_hash: BCrypt::Password.create(params['password'].to_s),
    registered_at: now,
    created_at: now,
    updated_at: now
  )
  user.save
  session[:user_id] = user.id
  redirect '/dashboard'
rescue Sequel::UniqueConstraintViolation
  halt 409, 'Ese email ya está registrado.'
end

get '/login' do
  erb :login
end

post '/login' do
  user = User.where(email: params['email'].to_s.strip.downcase).first
  halt 401, 'Credenciales inválidas.' unless user
  halt 401, 'Credenciales inválidas.' unless user.password_hash
  halt 401, 'Credenciales inválidas.' unless BCrypt::Password.new(user.password_hash) == params['password'].to_s

  session[:user_id] = user.id
  redirect '/dashboard'
end

get '/auth/google_oauth2/callback' do
  auth = request.env['omniauth.auth']
  email = auth.dig('info', 'email')
  uid = auth['uid']

  user = User.where(email: email).first || User.where(provider: 'google', provider_uid: uid).first
  unless user
    user = User.create(
      name: auth.dig('info', 'name') || 'Usuario Google',
      email: email,
      provider: 'google',
      provider_uid: uid,
      registered_at: now,
      created_at: now,
      updated_at: now
    )
  end

  session[:user_id] = user.id
  redirect '/dashboard'
end

get '/logout' do
  session.clear
  redirect '/'
end

get '/dashboard' do
  require_auth!
  @games = Game.where(user_id: current_user.id).reverse_order(:played_at).all
  game_ids = @games.map(&:id)

  players_by_game = game_ids.any? ?
    GamePlayer.where(game_id: game_ids).order(:position).all.group_by(&:game_id) : {}
  rounds_by_game = game_ids.any? ?
    Round.where(game_id: game_ids).order(:round_number).all.group_by(&:game_id) : {}

  finished_games = @games.select { |g| g.status == 'finished' }
  last_round_ids = finished_games.filter_map do |g|
    rounds_by_game[g.id]&.last&.id
  end
  scores_by_round = last_round_ids.any? ?
    RoundScore.where(round_id: last_round_ids).all.group_by(&:round_id) : {}

  @stats = {
    total:        @games.size,
    finished:     finished_games.size,
    in_progress:  @games.count { |g| g.status == 'in_progress' },
    total_rounds: rounds_by_game.values.sum(0, &:size)
  }

  @game_details = @games.map do |game|
    players  = players_by_game[game.id] || []
    rounds   = rounds_by_game[game.id]  || []
    winner   = nil
    if game.status == 'finished' && rounds.any?
      scores = scores_by_round[rounds.last.id] || []
      best   = scores.min_by { |s| s.accumulated_points }
      winner = players.find { |p| p.position == best&.player_position }&.name
    end
    { game: game, players: players, rounds: rounds, winner: winner }
  end

  @presets = PlayerPreset.where(user_id: current_user.id).order(:name).all
  erb :dashboard
end

get '/player_presets' do
  require_auth!
  content_type :json
  presets = PlayerPreset.where(user_id: current_user.id).order(:name).all
  presets.map { |p| { id: p.id, name: p.name, players: JSON.parse(p.players_json) } }.to_json
end

post '/player_presets' do
  require_auth!
  name    = params[:name].to_s.strip
  players = (JSON.parse(params[:players_json] || '[]') rescue [])
  halt 422, 'Nombre requerido' if name.empty?
  halt 422, 'Mínimo 2 jugadores' if players.size < 2
  PlayerPreset.create(user_id: current_user.id, name: name,
                      players_json: players.to_json, created_at: Time.now)
  content_type :json
  { ok: true }.to_json
end

delete '/player_presets/:id' do
  require_auth!
  preset = PlayerPreset.where(id: params[:id].to_i, user_id: current_user.id).first
  halt 404 unless preset
  preset.destroy
  content_type :json
  { ok: true }.to_json
end

get '/admin/labels' do
  require_admin!
  @samples = CardTrainingSample.order(Sequel.desc(:id)).all
  erb :labels
end

post '/admin/labels/:id' do
  require_admin!
  sample = CardTrainingSample[params[:id].to_i]
  halt 404 unless sample
  cards = params[:cards].to_s.upcase.split(/[\s,]+/).map(&:strip).reject(&:empty?)
  sample.update(confirmed_cards_json: cards.to_json, updated_at: Time.now)
  redirect '/admin/labels'
end

get '/games/new' do
  @default_rounds = DEFAULT_ROUNDS
  @optional_rounds = OPTIONAL_ROUNDS
  erb :new_game
end

get '/api/random-game-title' do
  content_type :json
  title = random_api_game_title
  halt 503, JSON.generate(error: 'No se pudo generar un título desde la API.') unless title

  JSON.generate(title: title)
end

post '/games' do
  rounds = selected_rounds(params)
  halt 422, 'Debes elegir al menos una ronda.' if rounds.empty?

  players = params.fetch('players', '').split(',').map(&:strip).reject(&:empty?)
  halt 422, 'Debes ingresar al menos 2 jugadores.' if players.size < 2
  halt 422, 'Se permiten como máximo 10 jugadores.' if players.size > 10

  guest_mode = params['mode'] == 'guest' || current_user.nil?
  current_time = now

  game = Game.create(
    user_id: current_user&.id,
    public_slug: unique_game_slug,
    title: params['title'].to_s.strip.empty? ? 'Partida Carioca' : params['title'].to_s.strip,
    played_at: current_time,
    status: 'in_progress',
    guest_expires_at: guest_mode ? (current_time + (30 * 24 * 60 * 60)) : nil,
    photo_consent: params['photo_consent'] == '1',
    rules_json: JSON.generate(parse_rules(params)),
    round_templates_json: JSON.generate(rounds),
    created_at: current_time,
    updated_at: current_time
  )

  players.each_with_index do |name, idx|
    GamePlayer.create(game_id: game.id, name: name, position: idx + 1, created_at: current_time, updated_at: current_time)
  end

  set_game_round_wizard(game.id, {
    'round_number' => 1,
    'round_type' => rounds.first,
    'current_player_position' => 1,
    'winner_position' => nil,
    'players_data' => {},
    'started_at' => current_time.to_i
  })

  redirect game_path(game)
end

get '/games/:id' do
  @game = find_game!(params[:id])
  redirect game_path(@game) if params[:id].to_s != (@game.public_slug || @game.id.to_s)

  @players = @game.game_players_dataset.order(:position).all
  @rounds = @game.rounds_dataset.order(:round_number).all
  @round_templates = JSON.parse(@game.round_templates_json)
  @rules = JSON.parse(@game.rules_json)
  @scoreboard = repair_accumulated_scores!(@game, @players)
  @leaderboard = game_leaderboard(@game, @players)
  @round_plan = next_round_plan(@game)
  @round_wizard = game_round_wizard(@game.id)
  @wizard_player = @round_wizard ? current_wizard_player(@players, @round_wizard) : nil
  @winner_position = @round_wizard ? @round_wizard['winner_position'] : nil
  @force_winner_for_current = if @round_wizard && @wizard_player
                                @winner_position.nil? && (@wizard_player.position == @players.last.position)
                              else
                                false
                              end

  erb :game_show
end

post '/games/:id/rounds/start' do
  game = find_game!(params[:id])
  ensure_round_allowed!(game)

  plan = next_round_plan(game)
  round_type = if plan[:base_round]
                 plan[:round_type]
               else
                 params['round_type'].to_s.strip
               end
  halt 422, 'Debes seleccionar un tipo de ronda extra.' if round_type.empty?

  clear_game_round_wizard(game.id)
  set_game_round_wizard(game.id, {
    'round_number' => plan[:round_number],
    'round_type' => round_type,
    'current_player_position' => 1,
    'winner_position' => nil,
    'players_data' => {},
    'started_at' => now.to_i
  })

  redirect game_path(game)
end

post '/games/:id/rounds/player/confirm_cards' do
  game = find_game!(params[:id])
  ensure_round_allowed!(game)

  wizard = game_round_wizard(game.id)
  halt 422, 'No hay ronda activa. Inicia una ronda primero.' unless wizard

  players = game.game_players_dataset.order(:position).all
  player = current_wizard_player(players, wizard)
  halt 422, 'Jugador actual inválido.' unless player

  rules = JSON.parse(game.rules_json)
  mode = params['entry_mode'].to_s
  is_last_player = (player.position == players.last.position)
  force_winner = wizard['winner_position'].nil? && is_last_player
  winner_marked = (params['mark_winner'].to_s == '1') || (params['entry_mode'].to_s == 'winner') || force_winner

  if winner_marked
    if wizard['winner_position'] && wizard['winner_position'].to_i != player.position
      halt 422, 'Ya existe un ganador para esta ronda.'
    end

    wizard['winner_position'] = player.position
    pdata = {
      'entry_mode' => 'winner',
      'photo_path' => nil,
      'source' => 'winner',
      'error' => nil,
      'raw_text' => nil,
      'overall_confidence' => nil,
      'card_confidences' => [],
      'needs_confirmation' => false,
      'low_confidence_reason' => nil,
      'debug_artifacts' => '{}',
      'cards' => [],
      'points' => 0
    }
    wizard['players_data'][player.position.to_s] = pdata
    wizard['pending_photo']&.delete(player.position.to_s)

    next_player = players.find { |p| p.position > player.position }
    if next_player
      wizard['current_player_position'] = next_player.position
      set_game_round_wizard(game.id, wizard)
      redirect game_path(game)
    end
  end

  if force_winner && !winner_marked
    halt 422, 'Debe marcarse ganador en el último jugador si aún no hay ganador.'
  end

  unless winner_marked
    unless %w[manual_cards manual_points photo scanner].include?(mode)
      halt 422, 'Modo de carga inválido.'
    end

    pdata = {
      'entry_mode' => mode,
      'photo_path' => nil,
      'source' => mode,
      'error' => nil,
      'overall_confidence' => nil,
      'card_confidences' => [],
      'needs_confirmation' => false,
      'low_confidence_reason' => nil,
      'debug_artifacts' => '{}',
      'cards' => [],
      'points' => 0
    }

    if mode == 'manual_points'
      points = params['manual_points'].to_i
      pdata['points'] = points
    elsif mode == 'manual_cards'
      cards = CardScoring.parse_cards(params['manual_cards_text'])
      halt 422, 'Ingresa al menos una carta válida.' if cards.empty?

      pdata['cards'] = cards
      pdata['points'] = CardScoring.score_cards(cards, rules)
    elsif mode == 'scanner'
      cards = CardScoring.parse_cards(params['cards_confirmed'].to_s)
      halt 422, 'No se detectaron cartas válidas.' if cards.empty?

      photo_path = nil
      if params['photo'] && params['photo'][:tempfile]
        photo_path = store_photo_with_consent(game, params['photo'], wizard['round_number'].to_i, player.position)
      end

      pdata['cards'] = cards
      pdata['predicted_cards'] = cards
      pdata['points'] = CardScoring.score_cards(cards, rules)
      pdata['photo_path'] = photo_path
      pdata['source'] = 'scanner'
      pdata['stage_used'] = 'scanner'
      pdata['model_version'] = 'yolo-scanner'
      pdata['overall_confidence'] = params['confidence'].to_f
      pdata['card_confidences'] = []
      pdata['needs_confirmation'] = false
      pdata['low_confidence_reason'] = nil
      pdata['debug_artifacts'] = '{}'
    else
      pending = wizard.dig('pending_photo', player.position.to_s)
      halt 422, 'Debes analizar la foto antes de confirmar.' unless pending

      edited_cards = CardScoring.parse_cards(params['cards_confirmed'])
      final_cards = edited_cards.empty? ? Array(pending['cards']) : edited_cards

      pdata['cards'] = final_cards
      pdata['predicted_cards'] = Array(pending['cards'])
      pdata['points'] = CardScoring.score_cards(final_cards, rules)
      pdata['photo_path'] = pending['photo_path']
      pdata['source'] = pending['source']
      pdata['stage_used'] = pending['stage_used']
      pdata['model_version'] = pending['model_version']
      pdata['error'] = pending['error']
      pdata['overall_confidence'] = pending['overall_confidence']
      pdata['card_confidences'] = pending['card_confidences']
      pdata['needs_confirmation'] = pending['needs_confirmation']
      pdata['low_confidence_reason'] = pending['low_confidence_reason']
      pdata['debug_artifacts'] = JSON.generate(compact_session_debug(pending))
    end

    wizard['players_data'][player.position.to_s] = pdata
    wizard['pending_photo']&.delete(player.position.to_s)
  end

  next_player = players.find { |p| p.position > player.position }
  if next_player
    wizard['current_player_position'] = next_player.position
    set_game_round_wizard(game.id, wizard)
    redirect game_path(game)
  else
    halt 422, 'La ronda debe tener un ganador antes de cerrarse.' unless wizard['winner_position']

    round = Round.create(
      game_id: game.id,
      round_number: wizard['round_number'].to_i,
      round_type: wizard['round_type'].to_s,
      total_points: 0,
      created_at: now,
      updated_at: now
    )

    total = 0
    players.each do |pl|
      rdata = wizard['players_data'][pl.position.to_s] || {}
      points = rdata['points'].to_i
      total += points
      accumulated = player_previous_accumulated(game, pl.position) + points

      cards = rdata['entry_mode'] == 'manual_points' ? [] : Array(rdata['cards'])
      round_score = RoundScore.create(
        round_id: round.id,
        player_position: pl.position,
        points: points,
        accumulated_points: accumulated,
        hand_photo_path: rdata['photo_path'],
        detected_cards_json: JSON.generate(cards),
        recognition_source: rdata['source'],
        recognition_error: rdata['error'],
        recognition_raw_text: nil,
        recognition_overall_confidence: rdata['overall_confidence'],
        recognition_card_confidences_json: JSON.generate(rdata['card_confidences'] || []),
        recognition_needs_confirmation: rdata['needs_confirmation'] ? true : false,
        recognition_low_confidence_reason: rdata['low_confidence_reason'],
        recognition_debug_artifacts_json: rdata['debug_artifacts'],
        entry_mode: rdata['entry_mode'],
        created_at: now,
        updated_at: now
      )

      record_card_training_sample(
        game: game,
        round: round,
        round_score: round_score,
        player_position: pl.position,
        rdata: rdata
      )
    end

    round.update(total_points: total, updated_at: now)
    game.update(updated_at: now)
    clear_game_round_wizard(game.id)
    redirect game_path(game)
  end
end

post '/games/:id/rounds/player/detect_cards' do
  game = find_game!(params[:id])
  ensure_round_allowed!(game)

  wizard = game_round_wizard(game.id)
  halt 422, 'No hay ronda activa.' unless wizard

  players = game.game_players_dataset.order(:position).all
  player = current_wizard_player(players, wizard)
  halt 422, 'Jugador actual inválido.' unless player

  started_at = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  detection = detect_cards_from_inputs(
    game: game,
    round_number: wizard['round_number'].to_i,
    player_position: player.position,
    photo_upload: params['photo'],
    manual_cards_text: nil
  )
  elapsed_ms = ((Process.clock_gettime(Process::CLOCK_MONOTONIC) - started_at) * 1000).round
  log_player_analysis(
    game_id: game.id,
    round_number: wizard['round_number'].to_i,
    player_position: player.position,
    detection: detection,
    elapsed_ms: elapsed_ms
  )

  wizard['pending_photo'] ||= {}
  wizard['pending_photo'][player.position.to_s] = {
    'cards' => detection[:cards],
    'photo_path' => detection[:photo_path],
    'source' => detection[:source],
    'stage_used' => detection[:stage_used],
    'model_version' => detection[:model_version],
    'error' => detection[:error],
    'overall_confidence' => detection[:overall_confidence],
    'card_confidences' => detection[:card_confidences],
    'latency_ms' => detection[:latency_ms],
    'stable_frames' => detection[:stable_frames],
    'n_cards_expected' => detection[:n_cards_expected],
    'n_cards_pred' => detection[:n_cards_pred],
    'needs_confirmation' => detection[:needs_confirmation],
    'low_confidence_reason' => detection[:low_confidence_reason]
  }
  set_game_round_wizard(game.id, wizard)

  content_type :json
  {
    ok: true,
    cards: detection[:cards],
    cards_detected: detection[:cards_detected],
    confidence: detection[:overall_confidence],
    frame_confidence: detection[:overall_confidence],
    stable_frames: detection[:stable_frames] || 1,
    latency_ms: detection[:latency_ms] || elapsed_ms,
    stage_used: detection[:stage_used],
    needs_confirmation: detection[:needs_confirmation],
    photo_path: detection[:photo_path],
    message: detection[:error].to_s.empty? ? nil : detection[:error]
  }.to_json
end

post '/games/:id/rounds/player/scan_frame' do
  content_type :json

  game = find_game!(params[:id])
  ensure_round_allowed!(game)
  wizard = game_round_wizard(game.id)
  return { ok: false, cards: [], confidence: 0.0, error: 'No hay ronda activa.' }.to_json unless wizard

  photo = params['photo']
  return { ok: false, cards: [], confidence: 0.0, error: 'No se recibió frame.' }.to_json unless photo&.dig(:tempfile)

  tmp_path = "/tmp/scan_#{SecureRandom.hex(6)}.jpg"
  File.open(tmp_path, 'wb') { |f| f.write(photo[:tempfile].read) }

  begin
    recognition = CardRecognizer.from_image(tmp_path)
    { ok: true, cards: recognition.cards, confidence: recognition.overall_confidence,
      needs_confirmation: recognition.needs_confirmation }.to_json
  rescue => e
    { ok: true, cards: [], confidence: 0.0, error: e.message }.to_json
  ensure
    File.delete(tmp_path) rescue nil
  end
end

post '/games/:id/photo_consent' do
  game = find_game!(params[:id])
  consent = params['photo_consent'] == '1'
  delete_game_photos!(game) if game.photo_consent && !consent
  game.update(photo_consent: consent, updated_at: now)
  redirect game_path(game)
end

get '/games/:id/photos/:file' do
  game = find_game!(params[:id])
  send_upload(game.id, params[:file])
end

get '/uploads/:game_id/:file' do
  require_admin!
  send_upload(params[:game_id], params[:file])
end

get '/privacidad' do
  erb :privacy
end

post '/games/:id/rounds/player/analyze' do
  call env.merge('PATH_INFO' => "/games/#{params[:id]}/rounds/player/detect_cards")
end

post '/games/:id/rounds/player/submit' do
  call env.merge('PATH_INFO' => "/games/#{params[:id]}/rounds/player/confirm_cards")
end

post '/games/:id/rounds/cancel' do
  game = find_game!(params[:id])

  clear_game_round_wizard(game.id)
  redirect game_path(game)
end

post '/games/:id/rounds/player/select' do
  game = find_game!(params[:id])
  wizard = game_round_wizard(game.id)
  halt 422, 'No hay ronda activa.' unless wizard

  position = params['player_position'].to_i
  players = game.game_players_dataset.order(:position).all
  halt 422, 'Jugador inválido.' unless players.any? { |p| p.position == position }

  wizard['players_data'].delete(position.to_s)
  wizard['pending_photo']&.delete(position.to_s)
  wizard['winner_position'] = nil if wizard['winner_position'].to_i == position
  wizard['current_player_position'] = position
  set_game_round_wizard(game.id, wizard)

  redirect game_path(game)
end

post '/games/:id/finish' do
  game = find_game!(params[:id])

  game.update(status: 'finished', updated_at: now)
  clear_game_round_wizard(game.id)
  redirect game_path(game)
end

post '/games/:id/rematch' do
  game = find_game!(params[:id])
  players = game.game_players_dataset.order(:position).map(&:name)

  new_game = Game.create(
    user_id:              current_user&.id,
    title:                "Revancha · #{game.title}",
    played_at:            now,
    status:               'in_progress',
    rules_json:           game.rules_json,
    round_templates_json: game.round_templates_json,
    public_slug:          unique_game_slug,
    created_at:           now,
    updated_at:           now
  )
  players.each_with_index do |name, i|
    GamePlayer.create(game_id: new_game.id, name: name, position: i + 1,
                      created_at: now, updated_at: now)
  end
  redirect game_path(new_game)
end
