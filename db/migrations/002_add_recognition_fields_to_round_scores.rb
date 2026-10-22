# frozen_string_literal: true

Sequel.migration do
  change do
    alter_table(:round_scores) do
      add_column :detected_cards_json, String, text: true
      add_column :recognition_source, String
      add_column :recognition_error, String, text: true
      add_column :recognition_raw_text, String, text: true
    end
  end
end
