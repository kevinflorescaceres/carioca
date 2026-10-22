# frozen_string_literal: true

require 'json'
require 'open3'

class RankOcr
  VariantResult = Struct.new(:rank, :confidence, :raw_text, :variant, keyword_init: true)

  WHITELIST = 'A23456789JQK10'.freeze

  def initialize(roi_path, tesseract_path: 'tesseract')
    @roi_path = roi_path
    @tesseract_path = tesseract_path
  end

  def run
    variants = %w[gray thresh adaptive high_contrast]
    variants.filter_map { |variant| run_variant(variant) }
  end

  private

  def run_variant(variant)
    stdout, stderr, status = Open3.capture3(
      @tesseract_path,
      @roi_path,
      'stdout',
      '--psm',
      '10',
      '-l',
      'eng',
      'tsv',
      '-c',
      "tessedit_char_whitelist=#{WHITELIST}",
      '-c',
      "user_defined_dpi=300"
    )

    return nil unless status.success?

    rank, conf = parse_best_token(stdout)
    return nil unless rank

    VariantResult.new(rank: rank, confidence: conf, raw_text: stdout.to_s[0, 250], variant: variant)
  rescue StandardError => e
    VariantResult.new(rank: nil, confidence: 0.0, raw_text: "#{variant}:#{e.message}", variant: variant)
  end

  def parse_best_token(tsv)
    best = nil
    tsv.to_s.each_line.drop(1).each do |line|
      cols = line.split("\t")
      next unless cols.size >= 12
      next unless cols[0] == '5'

      txt = cols[11].to_s.strip.upcase.gsub(/[^0-9A-Z]/, '')
      next if txt.empty?

      txt = '10' if %w[1O IO O1 OI].include?(txt)
      txt = 'J' if %w[I L].include?(txt)
      txt = txt[0] if txt.length > 2 && txt.start_with?('10')
      conf = cols[10].to_f
      next unless conf >= 0

      rank = normalize_rank(txt)
      next unless rank

      current = { rank: rank, conf: conf }
      best = current if best.nil? || current[:conf] > best[:conf]
    end

    return [nil, 0.0] unless best

    [best[:rank], best[:conf]]
  end

  def normalize_rank(token)
    return token if token.match?(/^(10|[2-9]|A|J|Q|K)$/)

    nil
  end
end
