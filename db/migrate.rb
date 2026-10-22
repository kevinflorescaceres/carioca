# frozen_string_literal: true

require 'sequel'
require_relative '../config/database'

Sequel.extension :migration
Sequel::Migrator.run(DB, 'db/migrations')
puts 'Migraciones ejecutadas.'
