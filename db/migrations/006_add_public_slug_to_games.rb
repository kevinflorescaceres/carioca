# frozen_string_literal: true

Sequel.migration do
  up do
    alter_table(:games) do
      add_column :public_slug, String
    end

    animals = %w[gato perro zorro puma lince rana pato mono oso]
    words = %w[coco mango luna sol menta kiwi lima pan miel nube]

    self[:games].order(:id).all.each do |game|
      animal = animals[game[:id] % animals.size]
      word = words[(game[:id] / animals.size) % words.size]
      suffix = game[:id].to_s(36)
      self[:games].where(id: game[:id]).update(public_slug: "#{animal}-#{word}-#{suffix}")
    end

    alter_table(:games) do
      set_column_not_null :public_slug
      add_index :public_slug, unique: true
    end
  end

  down do
    alter_table(:games) do
      drop_index :public_slug
      drop_column :public_slug
    end
  end
end
