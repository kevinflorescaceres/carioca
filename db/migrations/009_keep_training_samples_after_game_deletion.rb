# frozen_string_literal: true

# Guest games are deleted 30 days after they expire, and the confirmed labels in
# card_training_samples went with them (ON DELETE CASCADE). They are the training data for
# the card recognizer, so they now outlive the game: the foreign keys become nullable with
# ON DELETE SET NULL. The photos were never deleted with the game, so image_path stays valid.
Sequel.migration do
  up do
    alter_table(:card_training_samples) do
      drop_foreign_key [:game_id]
      drop_foreign_key [:round_id]
      drop_foreign_key [:round_score_id]
      set_column_allow_null :game_id
      set_column_allow_null :round_id
      set_column_allow_null :round_score_id
      add_foreign_key [:game_id], :games, on_delete: :set_null
      add_foreign_key [:round_id], :rounds, on_delete: :set_null
      add_foreign_key [:round_score_id], :round_scores, on_delete: :set_null
    end
  end

  down do
    # Samples whose game is gone can't satisfy NOT NULL again
    from(:card_training_samples).where(game_id: nil).or(round_id: nil).or(round_score_id: nil).delete
    alter_table(:card_training_samples) do
      drop_foreign_key [:game_id]
      drop_foreign_key [:round_id]
      drop_foreign_key [:round_score_id]
      set_column_not_null :game_id
      set_column_not_null :round_id
      set_column_not_null :round_score_id
      add_foreign_key [:game_id], :games, on_delete: :cascade
      add_foreign_key [:round_id], :rounds, on_delete: :cascade
      add_foreign_key [:round_score_id], :round_scores, on_delete: :cascade
    end
  end
end
