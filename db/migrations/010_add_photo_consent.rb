# frozen_string_literal: true

# Hand photos are stored only when the game opts in (games.photo_consent). Without consent the
# photo is analyzed from the upload's temp file and discarded, and the training sample keeps the
# confirmed and predicted cards without an image, so card_training_samples.image_path can be NULL.
Sequel.migration do
  up do
    alter_table(:games) do
      add_column :photo_consent, TrueClass, null: false, default: false
    end
    alter_table(:card_training_samples) do
      set_column_allow_null :image_path
    end
  end

  down do
    from(:card_training_samples).where(image_path: nil).delete
    alter_table(:card_training_samples) do
      set_column_not_null :image_path
    end
    alter_table(:games) do
      drop_column :photo_consent
    end
  end
end
