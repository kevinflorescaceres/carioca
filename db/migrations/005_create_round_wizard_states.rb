# frozen_string_literal: true

Sequel.migration do
  change do
    create_table?(:round_wizard_states) do
      primary_key :id
      foreign_key :game_id, :games, null: false, on_delete: :cascade
      String :payload_json, text: true, null: false
      DateTime :created_at, null: false
      DateTime :updated_at, null: false
      index :game_id, unique: true
    end
  end
end
