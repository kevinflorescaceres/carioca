# frozen_string_literal: true

require_relative '../config/database'

class User < Sequel::Model
  one_to_many :games
end

class Game < Sequel::Model
  many_to_one :user
  one_to_many :game_players
  one_to_many :rounds

  dataset_module do
    def active_guest
      where(user_id: nil).where { guest_expires_at > Time.now }
    end
  end
end

class GamePlayer < Sequel::Model
  many_to_one :game
end

class Round < Sequel::Model
  many_to_one :game
  one_to_many :round_scores
end

class RoundScore < Sequel::Model
  many_to_one :round
end

class RoundWizardState < Sequel::Model
  many_to_one :game
end

class PlayerPreset < Sequel::Model
  many_to_one :user
end

class CardTrainingSample < Sequel::Model
  many_to_one :game
  many_to_one :round
  many_to_one :round_score
end
