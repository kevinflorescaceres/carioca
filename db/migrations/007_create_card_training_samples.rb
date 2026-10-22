# frozen_string_literal: true

Sequel.migration do
  change do
    create_table(:card_training_samples) do
      primary_key :id
      foreign_key :game_id, :games, null: false, on_delete: :cascade
      foreign_key :round_id, :rounds, null: false, on_delete: :cascade
      foreign_key :round_score_id, :round_scores, null: false, on_delete: :cascade
      Integer :round_number, null: false
      String :round_type, null: false
      Integer :player_position, null: false
      String :image_path, null: false
      String :confirmed_cards_json, text: true, null: false
      String :predicted_cards_json, text: true, null: false
      String :entry_mode, null: false
      String :recognition_source
      String :recognition_stage
      String :model_version
      Float :overall_confidence
      String :notes, text: true
      DateTime :created_at, null: false
      DateTime :updated_at, null: false

      index :game_id
      index :round_id
      index :round_score_id, unique: true
    end
  end
end
