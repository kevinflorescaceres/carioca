# frozen_string_literal: true

Sequel.migration do
  change do
    alter_table(:round_scores) do
      add_column :recognition_overall_confidence, Float
      add_column :recognition_card_confidences_json, String, text: true
      add_column :recognition_needs_confirmation, TrueClass, default: false, null: false
      add_column :recognition_low_confidence_reason, String, text: true
      add_column :recognition_debug_artifacts_json, String, text: true
    end
  end
end
