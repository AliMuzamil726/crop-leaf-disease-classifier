-- Crop leaf disease classifier — LOCAL database (SQLite)
-- This is the LOCAL database for now. Later it will be replaced by
-- Supabase (online) with the same table structure.
-- File: database/schema.sql | Database file: database/crop_leaf.db
-- To rebuild: sqlite3 database/crop_leaf.db < database/schema.sql

CREATE TABLE IF NOT EXISTS classes (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    crop TEXT NOT NULL,
    disease TEXT NOT NULL,
    healthy INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_name TEXT,
    predicted_class TEXT NOT NULL,
    crop TEXT NOT NULL,
    disease TEXT NOT NULL,
    confidence REAL NOT NULL,
    top3_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL REFERENCES predictions(id),
    correct_class TEXT,
    note TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_class ON predictions(predicted_class);
