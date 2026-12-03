CREATE TABLE IF NOT EXISTS activations (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version integer NOT NULL CHECK (version > 0),
    previous_id bigint REFERENCES activations(id),
    operation_key text NOT NULL UNIQUE,
    reason text NOT NULL,
    status text NOT NULL CHECK (status IN ('pending', 'healthy', 'failed')),
    deadline timestamptz NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS active_model (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    activation_id bigint REFERENCES activations(id)
);
INSERT INTO active_model (singleton) VALUES (true) ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS predictions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    prediction_id uuid NOT NULL UNIQUE,
    activation_id bigint NOT NULL REFERENCES activations(id),
    features jsonb NOT NULL,
    probability double precision NOT NULL CHECK (probability BETWEEN 0 AND 1),
    predicted_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS predictions_activation_idx ON predictions (activation_id, id);

CREATE TABLE IF NOT EXISTS labels (
    prediction_id uuid PRIMARY KEY REFERENCES predictions(prediction_id),
    churn smallint NOT NULL CHECK (churn IN (0, 1)),
    received_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS monitoring_windows (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    activation_id bigint NOT NULL REFERENCES activations(id),
    first_event bigint NOT NULL REFERENCES predictions(id),
    last_event bigint NOT NULL REFERENCES predictions(id),
    report jsonb,
    quality jsonb,
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (activation_id, last_event)
);

CREATE TABLE IF NOT EXISTS retraining_jobs (
    key text PRIMARY KEY,
    activation_id bigint NOT NULL REFERENCES activations(id),
    prediction_ids uuid[] NOT NULL,
    result jsonb
);
