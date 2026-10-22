# frozen_string_literal: true

require 'json'
require 'net/http'
require 'open3'
require 'uri'

class CardRecognizer
  Recognition = Struct.new(
    :cards,
    :cards_detected,
    :overall_confidence,
    :frame_confidence,
    :card_confidences,
    :needs_confirmation,
    :error,
    :raw_text_summary,
    :source,
    :stage_used,
    :model_version,
    :stable_frames,
    :latency_ms,
    :n_cards_expected,
    :n_cards_pred,
    :per_card_conf,
    :low_confidence_reason,
    :debug_artifacts,
    keyword_init: true
  )

  CONFIDENCE_THRESHOLD = 0.72

  def self.from_image(image_path)
    new.from_image(image_path)
  end

  def from_image(image_path)
    strategy = ENV.fetch('CARD_RECOG_STRATEGY', 'hybrid')
    case strategy
    when 'yolo'
      ENV['VISION_SERVER_URL'] ? run_http_pipeline(image_path) : run_yolo_pipeline(image_path)
    when 'model'
      model_result = run_model_pipeline(image_path)
      return model_result if model_result && model_result.overall_confidence.to_f >= CONFIDENCE_THRESHOLD
      run_hybrid_pipeline(image_path)
    else
      run_hybrid_pipeline(image_path)
    end
  end

  private

  def run_http_pipeline(image_path)
    uri = URI("#{ENV.fetch('VISION_SERVER_URL')}/detect")
    boundary = SecureRandom.hex(16)
    filename = File.basename(image_path)
    file_content = File.binread(image_path)

    header = "--#{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"#{filename}\"\r\nContent-Type: image/jpeg\r\n\r\n".b
    footer = "\r\n--#{boundary}--\r\n".b
    body = header + file_content + footer

    http = Net::HTTP.new(uri.host, uri.port)
    http.read_timeout = 15
    http.open_timeout = 3
    req = Net::HTTP::Post.new(uri.path)
    req['Content-Type'] = "multipart/form-data; boundary=#{boundary}"
    req.body = body

    resp = http.request(req)
    payload = parse_payload(resp.body)
    always_ok = Object.new.tap { |s| s.define_singleton_method(:success?) { true } }
    rec = build_recognition(payload, '', always_ok)
    rec.source = 'yolo'
    rec
  rescue Errno::ECONNREFUSED, Net::OpenTimeout, Net::ReadTimeout, Errno::ECONNRESET, SocketError
    run_yolo_pipeline(image_path)
  end

  def run_hybrid_pipeline(image_path)
    python_bin = ENV.fetch('PYTHON_BIN', 'python3')
    output, stderr, status = Open3.capture3(python_bin, File.join(__dir__, 'card_recognizer_opencv.py'), image_path)
    payload = parse_payload(output)
    build_recognition(payload, stderr, status)
  end

  def run_yolo_pipeline(image_path)
    python_bin = ENV.fetch('PYTHON_BIN', 'python3')
    output, stderr, status = Open3.capture3(
      python_bin,
      File.join(__dir__, 'card_recognizer_yolo.py'),
      image_path,
      ENV.fetch('CARD_MODEL_PATH', '')
    )
    payload = parse_payload(output)
    rec = build_recognition(payload, stderr, status)
    rec.source = 'yolo'
    rec
  rescue Errno::ENOENT
    run_hybrid_pipeline(image_path)
  end

  def run_model_pipeline(image_path)
    python_bin = ENV.fetch('PYTHON_BIN', 'python3')
    output, stderr, status = Open3.capture3(
      python_bin,
      File.join(__dir__, 'card_model_infer.py'),
      image_path,
      ENV.fetch('CARD_MODEL_PATH', '')
    )
    payload = parse_payload(output)
    rec = build_recognition(payload, stderr, status)
    rec.source = 'model+fallback'
    rec
  rescue Errno::ENOENT
    nil
  end

  def build_recognition(payload, stderr, status)
    cards = payload['cards'] || []
    cards_detected = payload['cards_detected'] || cards.map.with_index do |rank, idx|
      conf = (payload['card_confidences'] || [])[idx]
      { 'bbox' => nil, 'rank' => rank, 'rank_conf' => conf, 'card_conf' => conf }
    end
    card_confidences = payload['card_confidences'] || []
    overall_confidence = payload['overall_confidence'].to_f
    stage_used = payload['stage_used'].to_s.empty? ? 'unknown' : payload['stage_used']
    model_version = payload['model_version'].to_s.empty? ? 'opencv+tesseract-v2' : payload['model_version']
    latency_ms = payload['latency_ms'].to_i
    n_cards_expected = payload['n_cards_expected']
    n_cards_pred = payload['n_cards_pred'] || cards.size
    per_card_conf = payload['per_card_conf'] || card_confidences
    error = payload['error'] || (status.success? ? nil : stderr.to_s.strip)

    low_confidence_reason = nil
    if cards.empty?
      low_confidence_reason = 'No se detectaron cartas válidas'
    elsif overall_confidence < CONFIDENCE_THRESHOLD
      low_confidence_reason = "Confianza global #{overall_confidence.round(3)} < #{CONFIDENCE_THRESHOLD}"
    end

    Recognition.new(
      cards: cards,
      cards_detected: cards_detected,
      overall_confidence: overall_confidence,
      frame_confidence: overall_confidence,
      card_confidences: card_confidences,
      needs_confirmation: !low_confidence_reason.nil? || !error.nil?,
      error: error,
      raw_text_summary: payload['raw_text_summary'].to_s,
      source: 'opencv+tesseract',
      stage_used: stage_used,
      model_version: model_version,
      stable_frames: payload['stable_frames'] || 1,
      latency_ms: latency_ms,
      n_cards_expected: n_cards_expected,
      n_cards_pred: n_cards_pred,
      per_card_conf: per_card_conf,
      low_confidence_reason: low_confidence_reason,
      debug_artifacts: JSON.generate({
        stderr: stderr.to_s[0, 400],
        raw_text_summary: payload['raw_text_summary'].to_s[0, 400],
        card_count: cards.size,
        stage_used: stage_used,
        model_version: model_version
      })
    )
  end

  def parse_payload(output)
    JSON.parse(output)
  rescue JSON::ParserError
    {
      'cards' => [],
      'card_confidences' => [],
      'overall_confidence' => 0.0,
      'cards_detected' => [],
      'stage_used' => 'invalid_output',
      'model_version' => 'opencv+tesseract-v2',
      'latency_ms' => 0,
      'n_cards_pred' => 0,
      'per_card_conf' => [],
      'error' => 'Salida de reconocimiento inválida',
      'raw_text_summary' => output.to_s[0, 400]
    }
  end
end
