# frozen_string_literal: true

module CardScoring
  module_function

  FACE_VALUES = {
    'J' => 11,
    'Q' => 12,
    'K' => 13
  }.freeze

  def normalize_rank(token)
    t = token.to_s.strip.upcase
    t = t.gsub(/[^0-9A-Z]/, '')
    t = '10' if %w[1O IO O1 OI].include?(t)
    t = 'J' if %w[I L].include?(t)
    t = 'Q' if t == '0'
    return 'JOKER' if %w[JOKER COMODIN COMODÍN WILD].include?(t)
    return 'A' if %w[A AS].include?(t)
    return t if t.match?(/^(10|[2-9]|J|Q|K)$/)

    nil
  end

  def parse_cards(input)
    text = input.to_s.upcase
    tokens = text.scan(/JOKER|COMODIN|COMODÍN|WILD|10|[2-9AJQK]|AS/)
    tokens.map { |t| normalize_rank(t) }.compact
  end

  def score_card(rank, rules)
    return rules['joker_points'].to_i if rank == 'JOKER'
    return rules['ace_points'].to_i if rank == 'A'

    monkey_mode = rules['monkey_mode'].to_s
    if %w[J Q K].include?(rank)
      return 10 if monkey_mode == '10'
      return FACE_VALUES.fetch(rank)
    end

    rank.to_i
  end

  def score_cards(ranks, rules)
    ranks.sum { |rank| score_card(rank, rules) }
  end
end
