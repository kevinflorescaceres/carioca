# frozen_string_literal: true

Sequel.migration do
  change do
    create_table(:player_presets) do
      primary_key :id
      foreign_key :user_id, :users, null: false, on_delete: :cascade
      String :name, null: false
      String :players_json, text: true, null: false
      DateTime :created_at, null: false
    end
  end
end
