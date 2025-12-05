CREATE TABLE IF NOT EXISTS mapper_training (
    id SERIAL PRIMARY KEY,
    ref_date TIMESTAMP NOT NULL,
    intent TEXT NOT NULL,
    prompt TEXT NOT NULL,
    target JSONB NOT NULL,
    source TEXT NOT NULL,
    date_added TIMESTAMP NOT NULL DEFAULT NOW()
);
