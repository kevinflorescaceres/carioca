# frozen_string_literal: true

Sequel.migration do
  change do
    create_table(:users) do
      primary_key :id
      String :name, null: false
      String :email, null: false, unique: true
      String :password_hash
      String :provider
      String :provider_uid
      DateTime :registered_at, null: false
      DateTime :created_at, null: false
      DateTime :updated_at, null: false
    end

    create_table(:games) do
      primary_key :id
      foreign_key :user_id, :users, null: true, on_delete: :set_null
      String :title, null: false
      DateTime :played_at, null: false
      String :status, null: false, default: 'in_progress'
      DateTime :guest_expires_at
      String :rules_json, text: true, null: false
      String :round_templates_json, text: true, null: false
      DateTime :created_at, null: false
      DateTime :updated_at, null: false
    end

    create_table(:game_players) do
      primary_key :id
      foreign_key :game_id, :games, null: false, on_delete: :cascade
      String :name, null: false
      Integer :position, null: false
      DateTime :created_at, null: false
      DateTime :updated_at, null: false
      index %i[game_id position], unique: true
    end

    create_table(:rounds) do
      primary_key :id
      foreign_key :game_id, :games, null: false, on_delete: :cascade
      Integer :round_number, null: false
      String :round_type, null: false
      Integer :total_points, null: false, default: 0
      DateTime :created_at, null: false
      DateTime :updated_at, null: false
      index %i[game_id round_number], unique: true
    end

    create_table(:round_scores) do
      primary_key :id
      foreign_key :round_id, :rounds, null: false, on_delete: :cascade
      Integer :player_position, null: false
      Integer :points, null: false
      Integer :accumulated_points, null: false
      String :hand_photo_path
      DateTime :created_at, null: false
      DateTime :updated_at, null: false
      index %i[round_id player_position], unique: true
    end
  end
end
