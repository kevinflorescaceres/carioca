# frozen_string_literal: true

Sequel.migration do
  change do
    alter_table(:round_scores) do
      add_column :entry_mode, String, null: false, default: 'photo'
    end
  end
end
