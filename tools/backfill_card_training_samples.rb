# frozen_string_literal: true

require 'json'
require 'time'

require_relative '../config/database'
require_relative '../app/models'

now = Time.now
created = 0

RoundScore.exclude(hand_photo_path: nil)
          .exclude(hand_photo_path: '')
          .exclude(detected_cards_json: nil)
          .order(:id)
          .each do |score|
  next if CardTrainingSample.where(round_score_id: score.id).first

  round = score.round
  next unless round

  cards = JSON.parse(score.detected_cards_json || '[]')
  next if cards.empty?

  CardTrainingSample.create(
    game_id: round.game_id,
    round_id: round.id,
    round_score_id: score.id,
    round_number: round.round_number,
    round_type: round.round_type,
    player_position: score.player_position,
    image_path: score.hand_photo_path,
    confirmed_cards_json: JSON.generate(cards),
    predicted_cards_json: JSON.generate([]),
    entry_mode: score.entry_mode || 'photo',
    recognition_source: score.recognition_source,
    recognition_stage: nil,
    model_version: nil,
    overall_confidence: score.recognition_overall_confidence,
    notes: 'legacy_backfill_no_prediction',
    created_at: now,
    updated_at: now
  )
  created += 1
end

puts JSON.generate(ok: true, created: created)
