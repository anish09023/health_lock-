# HealthLock AI

Flask healthcare application with role-based access, patient consent, audit logging,
and Phase 2 cryptographic protection for newly uploaded medical PDFs.

## Phase 2 security design

- New uploads are encrypted before being written to `UPLOAD_FOLDER` using AES-256-GCM.
- Every document gets a random 256-bit AES key and a unique 96-bit nonce. Document ID,
  patient ID, and AAD version are bound as authenticated additional data.
- The AES key is RSA-OAEP/SHA-256 wrapped for the server escrow and separately wrapped
  for the patient and each currently authorized doctor. A download requires both
  application authorization and a recipient-specific envelope.
- A doctor granted access later receives per-record envelopes after patient consent.
  Revocation blocks access even though the old envelope remains stored.
- The uploader signs the document hash and immutable encryption/record metadata using
  RSA-PSS/SHA-256. Download verifies the signature before key unwrapping, decrypts
  only after GCM authentication, and checks the original SHA-256 digest.
- Private keys are stored outside MySQL as password-encrypted PEM files by the
  development provider. Production must inject a `KeyProvider` implementation backed
  by a managed key vault or HSM. Private keys and plaintext documents are never sent
  to the AI monitoring engine.
- Encrypted file contents are never written to audit logs. Signed record metadata is
  immutable through the record edit route; create a new record to change it.

The database migration adds nullable crypto columns so existing Phase 1 rows and
tables are preserved. Phase 1 files must be converted after the migration and key
provisioning; until converted they have no crypto metadata and cannot be downloaded
through the Phase 2 secure retrieval route.

## Windows setup and migration

Run these commands from the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:FLASK_APP = "run.py"
$env:CRYPTO_KEY_PASSPHRASE = [System.Net.NetworkCredential]::new("", (Read-Host -AsSecureString "Crypto key storage passphrase")).Password
flask db upgrade
flask init-crypto-keys
flask migrate-legacy-records
python -m pytest -q
flask run --debug
```

`migrate-legacy-records` reads each legacy PDF from the configured storage directory,
encrypts it, creates envelopes for the patient and currently authorized doctors,
signs the migrated metadata with a dedicated migration identity, commits the new
metadata, and then removes the original plaintext file. It stops on the first invalid
or unavailable file; rerunning safely skips already encrypted records. Back up the
database and storage directory before running it, and verify the printed count.

Configure the existing database variables (`SECRET_KEY`, `DB_USER`, `DB_PASSWORD`,
`DB_HOST`, `DB_PORT`, and `DB_NAME`) as before. Also configure:

| Variable | Development setting | Purpose |
|---|---|---|
| `CRYPTO_KEY_PASSPHRASE` | Required; supply interactively as above | Encrypts private PEM files at rest |
| `CRYPTO_KEY_DIRECTORY` | `instance/keys` by default | Private key file directory; protect with Windows NTFS ACLs |
| `CRYPTO_AUTO_GENERATE_KEYS` | `true` in development by default | Allows first-use key provisioning |
| `UPLOAD_FOLDER` | `encrypted_storage` by default | Stores only encrypted document bytes for new uploads |
| `RATELIMIT_STORAGE_URI` | `memory://` locally; Redis required in production | Shared rate-limit state across application workers |

Keep the passphrase and key directory out of source control and backups accessible to
untrusted users. On Windows, restrict the key directory ACL to the application
service identity. A lost passphrase or private-key backup makes affected documents
unrecoverable.

Production requires `RATELIMIT_STORAGE_URI` to use `redis://` or `rediss://`; use
`rediss://` with TLS for production deployments and keep any Redis credentials in
your secret manager. The app refuses production startup when this setting is absent
or points to in-memory storage. Ensure the Redis service is reachable by every app
worker.

For production, construct the app with a `CRYPTO_KEY_PROVIDER` implementation backed
by your organization's key-management service and run with `ProductionConfig`.
Production refuses startup if no provider is configured. Provision identities for
new users with the provider's operational workflow. Do not copy development key files
into production.

### Key rotation and backup/recovery

Rotate an active key by its ID:

```powershell
flask rotate-crypto-key healthlock-server-encryption
```

The rotation creates a new immutable version and retains previous key versions so
existing records remain recoverable. Keep protected, access-controlled backups of
the encrypted PEMs and the passphrase in separate approved recovery systems. The
development provider exposes `backup_private_key(key_id, version, destination)` and
`restore_private_key(key_id, version, backup_path)` for copying/restoring encrypted
key files; restoration validates the passphrase before accepting the file.

## Local cryptography demonstrations

Run these from an activated virtual environment. They print only verification
results, not key bytes or document contents.

AES-256-GCM round-trip:

```powershell
python -c "from app.security.encryption import generate_aes_key,encrypt_document; from app.security.decryption import decrypt_document; k=generate_aes_key(); e=encrypt_document(b'%PDF-demo',k,b'demo-aad'); print(decrypt_document(e.ciphertext,k,e.nonce,e.tag,b'demo-aad') == b'%PDF-demo')"
```

RSA-PSS signature:

```powershell
python -c "from app.security.key_management import generate_rsa_key_pair; from app.security.digital_signature import sign_data,verify_signature; sk,pk=generate_rsa_key_pair(); data=b'document metadata'; sig=sign_data(sk,data); print(verify_signature(pk,data,sig))"
```

SHA-256 integrity verification:

```powershell
python -c "from app.security.hashing import sha256_hex,verify_hash_hex; data=b'%PDF-demo'; digest=sha256_hex(data); print(verify_hash_hex(data,digest)); print(verify_hash_hex(data+b'changed',digest))"
```

## Tests

```powershell
python -m pytest -q
```

Tests cover AES-GCM authentication failures, RSA-OAEP wrapping, RSA-PSS signatures,
SHA-256 verification, key version rotation, authorized and unauthorized uploads,
patient/doctor downloads, later patient-granted sharing, revocation, tamper rejection,
and audit events.

## Phase 3 metadata-only anomaly monitoring

The Phase 3 pipeline analyzes only coarse audit metadata (role, department, action,
coarse location/device category, time, access counts, and recent failure/frequency
counts). It does not read document bytes, patient history, crypto material, passwords,
or session tokens. Raw user IDs are used only for offline grouped evaluation and
transient frequency aggregates; persisted AI logs use keyed pseudonymous references.
Synthetic labels are experimental and are not confirmed healthcare fraud or evidence
of real-world model performance.

The synthetic generator creates role, department, timestamp, action, access-context,
device/location-category, count, duration, and authorization metadata. Normal
patient, doctor, and admin events use self, assigned, and administrative contexts
during weekday working hours. Its scenarios
include ordinary patient/doctor/admin activity plus high-volume access, failed-login
bursts, off-hours events, unauthorized attempts, unusual frequency, department
mismatch, and bulk downloads. It never imports production audit or patient data.

The standalone [access-log generator](./datasets/generate_access_logs.py) writes
5,000 reproducible synthetic events by default to
`datasets/synthetic_access_logs.csv`. It validates required fields, unique event IDs,
roles, action types, timestamps, non-negative counts and durations, authorization
statuses, and label distribution before saving. Run it from PowerShell with:

```powershell
.\.venv\Scripts\python.exe datasets\generate_access_logs.py --seed 42
```

Its schema-specific features use a separate preprocessing column set while the
existing model feature pipeline remains compatible with its current artifacts.

### Train the standalone Isolation Forest

The trainer uses the existing `datasets/synthetic_access_logs.csv` and does not
regenerate it. It splits by pseudonymous user, fits preprocessing on the training
partition, trains only on normal training rows, and evaluates on a held-out split
containing both normal and suspicious rows. Model labels follow scikit-learn
(`1` normal, `-1` anomaly); the reported anomaly score is the negated
`decision_function`, where higher is more anomalous—not a fraud probability.

```powershell
.\.venv\Scripts\python.exe -m app.ai_engine.train_model --seed 42 --contamination 0.08
```

Versioned artifacts and synthetic-only metrics are stored below
`trained_models/access_log_isolation_forest/`, separately from the existing
production model bundle. Inference is available through
`app.ai_engine.train_model.predict_anomaly(event)`. The results are experimental
and do not establish real-world healthcare fraud detection performance.

The feature pipeline derives hour, weekday, weekend, role, department, action,
location/device categories, self/assigned/administrative access context, preceding
role-access frequency, recent unique-record count, recent downloads, failed-login
count, request duration in milliseconds at the audit event, authorization status,
and unusual-time indicators. It excludes direct identifiers from estimator inputs.
Training rejects datasets without the generator's
`data_source=synthetic` marker; the marker prevents accidental ingestion but is not
cryptographic provenance proof. The preprocessing transformer imputes missing values,
scales numeric features, and one-hot encodes categories; it is fitted only on the
training partition. Isolation Forest is trained on normal training rows with
contamination `0.08` and a reproducible random seed. Its score is the negated
decision function (higher means more anomalous), not a probability. A class-balanced
Random Forest is also evaluated against synthetic labels for comparison.

### Generate data and train models

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe datasets\generate_synthetic_access_logs.py --rows 10000 --seed 42
$bytes = New-Object byte[] 32
$rng = [Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($bytes)
$rng.Dispose()
$env:AI_MODEL_SIGNING_KEY = [Convert]::ToBase64String($bytes)
$bytes = New-Object byte[] 32
$rng = [Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($bytes)
$rng.Dispose()
$env:AI_PSEUDONYM_KEY = [Convert]::ToBase64String($bytes)
$env:FLASK_APP = "run.py"
.\.venv\Scripts\python.exe -m flask --app run.py db upgrade
.\.venv\Scripts\python.exe -m flask --app run.py train-ai-models --seed 42
.\.venv\Scripts\python.exe -m flask --app run.py run --debug
.\.venv\Scripts\python.exe -m pytest -q
```

Keep both generated values in an approved secret store for future runs and application
restarts; the model signing key must remain stable or existing model manifests will
fail verification. The keys are separate. Do not commit them or place them in source
code. Production must provision them as environment secrets and use a protected,
trusted model-artifact directory. Run `flask train-ai-models --seed 42 --no-db` to
generate locally signed artifacts and reports without inserting a `ModelMetadata`
row. The command writes versioned and current model artifacts plus `model_metadata.json`,
`evaluation_report.json`, and `explainability_report.json` under `trained_models/`.
The reports identify the held-out grouped split and synthetic-only caveat.

`flask db upgrade` applies the existing Phase 3 tables after Phase 2 and the additive
`audit_logs.duration_ms` field used for historical duration features. The new field is
nullable, so existing audit rows and other tables are preserved. Back up the database
first and use the application's normal migration procedure. Set `AI_MODEL_DIRECTORY`,
`AI_DATASET_PATH`, and `AI_RANDOM_SEED` to
override local defaults. Risk policy can be configured with
`AI_RISK_MEDIUM_THRESHOLD`, `AI_RISK_HIGH_THRESHOLD`, and
`AI_RISK_CRITICAL_THRESHOLD`; the defaults are 0.25, 0.50, and 0.75. They are
prioritization thresholds, not probabilities. `AI_ISOLATION_CONTAMINATION` controls
the Isolation Forest contamination setting and defaults to `0.08`.

After training, relevant audit events are analyzed after the audit row is committed.
The signed preprocessing/model bundle is verified and cached per model-directory
metadata version and signing-key fingerprint; requests do not retrain or reload it.
If signed artifacts are unavailable, a metadata-only rule score can still be saved,
but the prediction is `MODEL_UNAVAILABLE` and anomaly status is unknown—not normal.
Unexpected monitoring failures are rolled back separately from the already-committed
audit row and logged using only the audit ID and failure class. An ML flag never
blocks an otherwise-authorized operation. Only HIGH and CRITICAL risk levels create
alerts. Only administrators can view filtered system-wide
analytics at `/admin/ai-dashboard` (with the earlier overview retained at
`/dashboard/security`), analysis logs at
`/dashboard/security/analysis`, alert details and resolution at
`/dashboard/security/alerts`, and model evaluation records at
`/dashboard/security/models`. The browser alert and analysis pages are available
at `/admin/ai-alerts` and `/admin/ai-analysis`; the same GET endpoints return JSON
when the client requests `application/json`. Dashboard charts and summaries use
database aggregations, and saved model metrics are explicitly labeled as synthetic
evaluation results. JSON Admin endpoints are also available at
`GET /admin/ai-alerts`, `GET /admin/ai-alerts/<id>`,
`POST /admin/ai-alerts/<id>/resolve`, and `GET /admin/ai-analysis`. Alert updates are
CSRF-protected and audited. Alerts transition from OPEN to UNDER_REVIEW or RESOLVED,
or from UNDER_REVIEW to RESOLVED; resolved alerts are terminal. Dashboard and API
user references are pseudonymous, not direct user identifiers. Reports and scores
must be reviewed by a human and are not proof of malicious activity.
The list APIs support pagination, date ranges, alert status, and risk-level filters.
The audit trigger set includes login success/failure, record view/download,
unauthorized access, bulk-download events, consent/permission changes, and
administrator dashboard access. Existing consent routes record these as
`PERMISSION_GRANTED` and `PERMISSION_REVOKED`; there is no separate bulk-download
route in the current application, but a `BULK_DOWNLOAD` audit event is recognized.
Each analysis retains a nullable FK to its audit row and a keyed pseudonymous user
reference; system events without a user are supported. Alerts persist their
contributing indicators as metadata JSON.

The risk score is a configurable 0-100 review-priority score, not a probability.
Initial thresholds are LOW 0-24, MEDIUM 25-49, HIGH 50-74, and CRITICAL 75-100.
Record/download volume and current/historical access frequency are each combined
into one normalized indicator to reduce correlated-signal double counting.
Configure thresholds with `AI_RISK_SCORE_MEDIUM_THRESHOLD`,
`AI_RISK_SCORE_HIGH_THRESHOLD`, and `AI_RISK_SCORE_CRITICAL_THRESHOLD`; configure
the default weights with `AI_RISK_WEIGHT_MODEL_ANOMALY`,
`AI_RISK_WEIGHT_FAILED_LOGIN`, `AI_RISK_WEIGHT_UNAUTHORIZED`,
`AI_RISK_WEIGHT_ACCESS_VOLUME`, `AI_RISK_WEIGHT_UNUSUAL_HOUR`, and
`AI_RISK_WEIGHT_ACCESS_FREQUENCY`. The anomaly margin is normalized as
`clip(max(score, 0) / AI_RISK_ANOMALY_SCORE_SCALE, 0, 1)`; its default scale is
`0.2`. Negative (normal-direction) margins contribute no anomaly points. These are
initial demonstration settings, not validated universal security thresholds.

Migration `b3c2d1f6a804` adds nullable `security_alerts.resolved_at`, backfills it
from prior acknowledgements for resolved alerts, and converts prior fractional risk
scores to the new 0-100 scale. Migration `6a2c91f8e043` adds the nullable unique
`ai_analysis_logs.audit_log_id` foreign key and nullable
`security_alerts.contributing_indicators` JSON column. Existing analysis event hashes
cannot be reversed to recover old audit IDs, so historical `audit_log_id` values
remain NULL while their original event references are preserved. Both migrations are
additive and preserve existing tables and rows.

### Phase 3 validation

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_ai_engine.py
.\.venv\Scripts\python.exe -m pytest -q
```

The training report is produced by `flask train-ai-models`; no synthetic evaluation
metrics should be represented as clinical or real-world security performance.

