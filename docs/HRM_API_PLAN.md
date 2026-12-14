# Face Recognition Attendance: HRM API Plan

Date: 14 December 2026  
Status: Proposed architecture and implementation plan

This document describes the current project, how to divide its responsibilities,
what to improve, and how to expose it to Human Resource Management (HRM) applications.
Proposed endpoints and database tables are not implemented yet.

## 1. Project overview

The project is a local attendance application. It captures images from a webcam
attached to the server, recognizes enrolled people, saves attendance in MySQL,
and displays a browser dashboard.

Current stack:

- Python and FastAPI for the application and HTTP endpoints.
- OpenCV for webcam capture, overlays, and video encoding.
- DeepFace with ArcFace for face embeddings.
- NumPy for cosine-distance matching.
- MySQL for attendance records.
- A local pickle file for embeddings and names.
- HTML, CSS, and JavaScript for the dashboard.

Current workflow:

```text
Server webcam
  -> detect faces and generate embeddings
  -> compare with registered embeddings
  -> save recognized name and local timestamp
  -> display video and attendance history
```

### Current code responsibilities

| File | Responsibility |
| --- | --- |
| `main.py` | Application startup, routes, name validation, dashboard rendering |
| `vision.py` | Camera ownership, shared status, embeddings, overlays, MJPEG encoding |
| `register.py` | Collect 25 samples and save them under a name |
| `face_store.py` | Store templates, migrate legacy files, match faces, refresh cached matcher |
| `attendance.py` | Process video, recognize people, apply in-memory cooldown, save attendance |
| `database.py` | Schema setup, attendance inserts, dashboard queries |
| `config.py` | Environment settings and recognition/attendance constants |
| `templates/index.html` | Dashboard, stream controls, API calls, status polling |
| `tests/test_face_store.py` | Storage, concurrency, matcher refresh, and mocked attendance tests |

### Existing HTTP interface

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/` | Dashboard |
| GET | `/video_feed/register/{name}` | Start enrollment using the server webcam |
| GET | `/video_feed/attendance` | Start webcam recognition and recording |
| POST | `/api/stop` | Stop active camera streams |
| GET | `/api/users` | List registered names and sample counts |
| DELETE | `/api/users/{name}` | Delete matching face templates |
| GET | `/api/status` | Return global camera status |
| GET | `/api/stats` | Dashboard counts |
| GET | `/api/attendance/today` | Today's records grouped by name |
| GET | `/api/attendance` | Recent attendance records, with a bounded limit |

These endpoints have no authentication. The registration GET endpoint changes
state, and camera operations share one global session. They are intended for the
current local workflow, not direct deployment as a shared HRM service.

### Improvements already completed

- Names and embeddings save together in `Dataa/faces.pkl`.
- Saves use a temporary file, flush, filesystem synchronization, and atomic replacement.
- Reads and writes share an in-process lock.
- Legacy files migrate automatically; old files remain as backups.
- Corrupt or incomplete saved data raises an error rather than being overwritten as empty data.
- Active attendance refreshes its matcher after successful registration changes.
- An empty matcher returns no match instead of crashing.
- Thirteen automated tests passed at the time this plan was written.

These changes support one server process. They do not provide cross-process locking
or distributed matcher invalidation. Camera and database behavior in the attendance
regression test uses substitutes rather than real hardware or MySQL.

## 2. Target product and scope

Build an authenticated enrollment and attendance API that accepts captures from
HRM browsers, mobile apps, or dedicated kiosks. Keep the existing dashboard as a
client of that API.

The first milestone is:

> An authorized client submits an employee capture, the service verifies it,
> saves one attendance event, and the HRM retrieves that event reliably.

### Ownership boundaries

| HRM owns | Attendance service owns |
| --- | --- |
| Employee profiles and employment status | Local employee references and synchronization status |
| Departments and organizational structure | Face enrollment and template lifecycle |
| Shift rules, holidays, leave | Recognition and presence-check results |
| Late/absent/overtime calculations | Accepted check-in and check-out events |
| Payroll | Capture, enrollment, delivery, and administrative audit records |

Start with one application containing clear modules. Separate deployment of
inference or integration workers can follow measured capacity requirements.

## 3. Module split

| Module | Owns | Must not own |
| --- | --- | --- |
| API | Request parsing, response schemas, permission dependencies | Camera loops or matching calculations |
| Employees | Stable IDs, external HRM mapping, active status | Payroll calculations |
| Enrollment | Authorized capture validation and template replacement | Client-supplied identity without authorization |
| Recognition | Image decoding, quality checks, embeddings, matching | Attendance inserts or UI rendering |
| Attendance | Verification workflow, event rules, deduplication, transactions | Webcam management |
| Repositories | Database reads/writes and transaction participation | HTTP responses |
| Security | Authentication, scopes, tenant and resource permissions | Trusting an organization supplied in a request body |
| Integrations | HRM mapping, outbox delivery, retries | Changing accepted recognition results |
| Camera clients | Device/browser capture and user feedback | Final attendance authorization |
| Administration UI | Enrollment management, history, operational errors | Direct embedding/database access |

Suggested structure:

```text
app/
  main.py
  api/
    employees.py
    enrollments.py
    attendance.py
    health.py
  schemas/
  services/
    enrollment.py
    recognition.py
    attendance.py
  repositories/
  models/
  integrations/
  core/
    config.py
    security.py
    errors.py
clients/
  dashboard/
  kiosk/
migrations/
tests/
```

Use FastAPI routers to group endpoints. Extract recognition functions from
`vision.py` first; they should accept image data without opening a camera.
Move capture, drawing, and MJPEG behavior into the local camera client.

## 4. Recognition modes

| Mode | Input identity | Comparison | Initial use |
| --- | --- | --- | --- |
| Verification, 1:1 | Authenticated employee identity | Their own enrolled templates | Recommended first version for HRM apps |
| Identification, 1:N | Authorized kiosk identity | Active employees within the kiosk's organization | Later, if shared kiosks are required |

For self-service attendance, derive employee identity from a validated login token
or server-side mapping. Do not let ordinary employees choose another employee ID.
For enrollment, require an authorized operator or a controlled self-enrollment
process that establishes ownership before storing a face.

Face similarity does not prove live presence. A plain uploaded photo can be
replayed. Select and evaluate a liveness/presence protocol before relying on
unattended face attendance. An idempotency key prevents duplicate requests; it
does not establish capture freshness or stop photo spoofing.

## 5. Improvement backlog

### Required for the first HRM integration

- Introduce stable employee IDs; names become editable display values.
- Add an external HRM ID with a unique organization/source mapping.
- Accept client captures instead of opening the server webcam.
- Add authentication and employee, operator, integration, and device permissions.
- Enforce organization boundaries if serving multiple companies.
- Store templates and events in database-backed storage with migrations.
- Add explicit `check_in` and `check_out` event types.
- Replace in-memory duplicate prevention with persisted, transactional rules.
- Store authoritative server timestamps in UTC; configure organization timezones for reports.
- Return consistent, documented errors and request IDs.
- Reject invalid, oversized, blurred, tiny, and multiple-face captures.
- Distinguish model/infrastructure failures from ordinary no-face/no-match outcomes.
- Return success only after the attendance transaction commits.

### Required before broader production use

- Calibrate thresholds using representative enrolled and unknown people.
- Evaluate presentation attacks such as phone photos and video replay.
- Version templates by embedding model and preprocessing configuration.
- Validate zero-length, non-finite, and incompatible embeddings.
- Validate enrollment consistency so one employee's samples cannot mix identities.
- Use diverse, quality-checked enrollment captures; avoid treating 25 adjacent frames as 25 independent samples.
- Add request rate limits and bounded inference concurrency.
- Encrypt transport and protect stored templates with restricted access and encryption.
- Define biometric collection, retention, deletion, and backup-expiry procedures.
- Ensure deletion covers caches and eventual backup expiry; the current retained legacy backups still contain old face data.
- Pin/test dependency versions and review model/weight usage terms for the intended distribution.
- Add connection pooling, readiness checks, structured logs, and latency/error metrics.
- Plan worker-safe cache invalidation before enabling multiple API processes.
- Avoid logging raw captures, templates, secrets, or unnecessary personal data.

## 6. Proposed API contract

All paths below use `/api/v1`. They are proposed, not existing endpoints.

| Method | Path | Purpose | Caller |
| --- | --- | --- | --- |
| POST | `/employees` | Create an HRM employee mapping | HR or integration |
| GET | `/employees` | Paginated employee list | HR or integration |
| GET | `/employees/{id}` | Employee details and status | Authorized caller |
| PATCH | `/employees/{id}` | Update display data or active status | HR or integration |
| POST | `/employees/{id}/enrollments` | Enroll or atomically replace templates | Authorized enrollment operator |
| GET | `/employees/{id}/enrollment` | Enrollment status, counts, and model version | Authorized caller |
| DELETE | `/employees/{id}/enrollment` | Delete active face templates | Authorized HR/operator |
| POST | `/attendance/events` | Verify a capture and record an event | Employee or authorized device |
| GET | `/attendance/events` | Filtered, paginated event history | HR or integration |
| GET | `/attendance/events/{id}` | Retrieve an event | Authorized caller |
| GET | `/health/live` | Process liveness | Infrastructure |
| GET | `/health/ready` | Database and model readiness | Infrastructure |

Optional later APIs:

- Guided enrollment sessions and capture progress.
- Organization-scoped kiosk identification and attendance.
- Attendance correction requests with immutable audit history.
- Webhook subscriptions and delivery inspection.
- Incremental employee and event synchronization.

Do not expose raw embeddings in ordinary employee or enrollment responses.
Do not accept a client-supplied `matched: true` as authorization to record attendance.

### Attendance request

Use `multipart/form-data` with these fields:

| Field | Requirement |
| --- | --- |
| `image` | Required capture; bounded bytes, decoded dimensions, and accepted formats |
| `event_type` | Required: `check_in` or `check_out` |
| `client_event_id` | Required stable identifier reused for network retries |
| `captured_at` | Optional client timestamp; retained separately and treated as untrusted |
| Presence evidence | Protocol-dependent; not replaced by a boolean from the client |

Organization, employee, and device permissions come from validated credentials
and server-side mappings. A browser must not contain a shared integration secret.
Prefer validating the HRM's identity provider tokens or exchanging credentials
through the HRM backend rather than creating a second employee password system.

### Attendance workflow

1. Authenticate and authorize the caller.
2. Resolve organization and allowed employee/device scope.
3. Check whether the client event ID already has an accepted result.
4. Decode and validate the capture and presence evidence.
5. Generate a compatible embedding and verify the active employee.
6. In a transaction, recheck active/enrollment state and apply event rules.
7. Insert the attendance event and, if needed, its outbox event.
8. Commit, then return the accepted result.
9. Deliver to the HRM asynchronously when webhook delivery is enabled.

Successful response example:

```json
{
  "event_id": "evt_123",
  "employee_id": "emp_456",
  "event_type": "check_in",
  "recorded_at": "2026-12-14T04:00:00Z",
  "duplicate": false
}
```

A retried accepted request returns the original event ID and timestamp with
`duplicate: true`. Reusing a client event ID for a different operation returns a
conflict. Scope the unique key by organization and authenticated client; retain
enough normalized request metadata to detect conflicting reuse.

A separate business policy may suppress repeated check-ins with different client
IDs. Define that policy explicitly rather than treating the existing five-minute
cooldown as a complete attendance rule. Enforce it transactionally across workers.

### Errors and reporting

Example error:

```json
{
  "error": {
    "code": "MULTIPLE_FACES",
    "message": "Submit a capture containing one face."
  },
  "request_id": "req_123"
}
```

Document stable codes for invalid images, no face, multiple faces, poor quality,
no match, inactive employee, failed presence checks, duplicate conflicts, and
unavailable dependencies. Keep authentication/authorization failures distinct
from recognition outcomes. Avoid returning database exception text to clients.

Use cursor pagination and filters such as employee, event type, and time range.
For incremental synchronization, use a stable server-side sequence or cursor that
cannot miss late-arriving events with older capture timestamps.

## 7. Database plan

Keep MySQL initially; a database replacement is not required to expose an API.

| Table | Main contents |
| --- | --- |
| `organizations` | Company identity and reporting timezone, when multi-company support is needed |
| `employees` | Internal ID, organization, HRM source/reference, name, active status |
| `face_templates` | Employee ID, embedding, model/preprocessing version, quality metadata, enrollment date |
| `attendance_events` | Employee, organization, event type, UTC server time, optional capture time, client event ID, device |
| `devices` | Device identity, organization, credential reference, active status |
| `audit_logs` | Enrollment, deletion, status changes, and administrative actions |
| `outbox_events` | Event payload/reference, delivery state, attempts, next retry time |

Important constraints and behavior:

- Unique organization/HRM-source/external-employee mapping.
- Foreign keys between employee, templates, and attendance events.
- Unique organization/client/client-event-ID constraint.
- Index event queries by organization, employee, and server time as needed.
- Tenant-scoped queries and object-level permissions on every operation.
- Atomic template replacement so failed enrollment does not erase valid templates.
- Model compatibility checks before comparing templates.
- Attendance rechecks enrollment/status before commit, preventing a concurrent
  deletion or deactivation from authorizing a later event.

For migration, map legacy names to confirmed HRM employees. Do not automatically
merge people based only on equal names. Back up and validate imports before
switching reads to database templates. Preserve old attendance history with its
migration provenance rather than inventing employee mappings or event types.

## 8. HRM integration

Start with one integration and one delivery method:

| Method | Behavior |
| --- | --- |
| Pull | HRM reads attendance through a paginated incremental cursor |
| Webhook | Service pushes accepted events to an approved HRM endpoint |

For webhook delivery:

- Save attendance and its outbox entry in the same transaction.
- Deliver outside the recognition request.
- Sign requests and include an event ID and delivery timestamp.
- Retry failures with backoff and expose exhausted deliveries for review.
- Require the receiver to deduplicate event IDs; retries can deliver more than once.
- Validate webhook destinations and restrict outbound network access.
- Support credential/signing-key rotation.

The HRM should communicate employment changes promptly. Define acceptable sync
delay and behavior when employee status cannot be refreshed.

## 9. Verification checklist

### Identity and access

- Two employees with the same name remain distinct.
- Employees cannot enroll, delete, or view another employee without permission.
- A company cannot read, modify, or identify employees belonging to another company.
- Disabled employees and revoked devices cannot submit accepted attendance.

### Recognition and enrollment

- Invalid bytes and oversized decoded images are rejected.
- No-face, multiple-face, blur, lighting, and face-size checks work.
- False acceptance/rejection are measured using representative captures.
- Phone photos and replay attempts are evaluated separately from similarity accuracy.
- Enrollment cannot silently combine multiple identities.
- Template deletion/replacement takes effect in every active worker.
- Empty enrollment stores and incompatible model versions are handled safely.

### Attendance and integration

- Concurrent retries create one accepted event.
- Conflicting client event ID reuse fails clearly.
- Duplicate protection survives restart and multiple workers.
- Concurrent deletion/deactivation prevents later unauthorized event commits.
- Check-in/out policies are tested explicitly.
- UTC storage and company-local daily boundaries are correct.
- Database or model failures never return false success.
- HRM delivery retries do not lose events; receiving systems deduplicate retries.
- Incremental synchronization does not skip delayed or concurrent events.

### Operations

- Model readiness is checked before serving recognition traffic.
- Inference concurrency and request size are bounded.
- Metrics cover latency, errors, queue depth, and delivery failures.
- Backups can be restored and expired biometric backups are removed according to policy.
- Logs omit sensitive captures, templates, and credentials.

Existing regression suite:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## 10. Implementation roadmap

| Phase | Work | Completion condition |
| --- | --- | --- |
| 1. Identity and persistence | Employee IDs, HRM mappings, migrations, database template repository | Confirmed employee mappings and validated legacy import |
| 2. Extract processing | Separate capture from quality checks, embeddings, and matching | Recognition tests run without a webcam or HTTP server |
| 3. Secure API | Authentication, permissions, versioned routes, upload enrollment and verification | Authorized remote clients can enroll and verify scoped employees |
| 4. Reliable attendance | Transactions, active-state rechecks, idempotency, event types, UTC times | Concurrent requests and restarts preserve event correctness |
| 5. Client integration | Update dashboard or HRM client to submit captures | Remote capture works without the API server opening a webcam |
| 6. HRM synchronization | Implement pull cursors or transactional outbox/webhooks | One HRM receives events reliably and deduplicates retries |
| 7. Production validation | Presence protection, accuracy evaluation, load tests, monitoring, retention | Deployment criteria pass on representative hardware and data |

## 11. Decisions to settle before implementation

- Which HRM is the first integration, and what identity provider does it use?
- Is the first client a logged-in employee app or a shared kiosk?
- Is one company sufficient initially, or is multi-company support required immediately?
- Does the HRM want raw check-in/out events or a richer attendance policy here?
- What enrollment authorization and presence-check process will be used?
- What deployment hardware, peak request volume, and acceptable latency are expected?
- What capture/template retention and deletion rules should the deployment follow?

Suggested starting scope: one HRM, verification for logged-in employees,
database-backed templates, authenticated uploads, and reliable event retrieval.

## References

- [FastAPI: application structure and routers](https://fastapi.tiangolo.com/tutorial/bigger-applications/)
- [FastAPI: uploaded files](https://fastapi.tiangolo.com/tutorial/request-files/)
- [OWASP: object-level authorization](https://api-security.owasp.org/editions/2023/en/0xa1-broken-object-level-authorization/)
