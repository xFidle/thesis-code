# Spec: Anonymous installation auth

## Problem Statement

The microservice's endpoints are open. Anyone who can reach `/predict` can call it, and the service cannot tell one mobile app install from another. That rules out rate limiting by client, which is the next step and will use Redis. It also leaves a public endpoint for anyone to abuse. The mobile app has no users, accounts or passwords, and should not need them: each install should get an identity silently on first launch and keep it for as long as the app is in use.

## Solution

Every app install becomes an **installation** with a server-generated identity. On first launch the app calls an anonymous auth endpoint and gets back its installation id plus a token pair:

- a short-lived **access token** (a JWT, valid for 15 minutes) sent with every protected request;
- a long-lived **refresh token** (an opaque string, valid for 30 days) used to get a new token pair when the access token expires.

Refresh tokens rotate. Each refresh returns a new pair, and the old refresh token can't be used again. If a refresh token that was already used shows up a second time, the service treats it as stolen and revokes every token of that installation. The app then has to start over as a new installation.

If the app stays unused for longer than the refresh token's lifetime, its identity is gone and it calls the anonymous endpoint again. A daily cleanup deletes expired tokens and installations that have nothing left.

## User Stories

1. As a mobile app, I want to get an identity without the user entering anything, so that first launch has no friction.
2. As a mobile app, I want `POST /auth/anonymous` to take no request body, so that I don't have to generate or keep any device identifier myself.
3. As a mobile app, I want the anonymous endpoint to return my installation id, so that I can show it in debug screens and attach it to bug reports.
4. As a mobile app, I want the anonymous endpoint to return an access token and a refresh token, so that I can call protected endpoints straight away.
5. As a mobile app, I want responses in the standard OAuth2 token shape (`access_token`, `refresh_token`, `token_type`, `expires_in`), so that existing HTTP client libraries handle them without custom code.
6. As a mobile app, I want `expires_in` in the response, so that I can refresh before the access token expires instead of waiting for a 401.
7. As a mobile app, I want to send the access token as `Authorization: Bearer <token>`, so that I follow the usual convention.
8. As a mobile app, I want to exchange my refresh token for a new token pair at `POST /auth/refresh`, so that my session continues after the access token expires.
9. As a mobile app, I want every refresh to give me a new refresh token, so that my session can last indefinitely while the app is in active use.
10. As a mobile app, I want a refresh token to stay valid for 30 days, so that a user who opens the app every few weeks keeps the same identity.
11. As a mobile app, I want every auth failure to be a plain 401, so that I need only one recovery path: call `/auth/anonymous` again.
12. As a mobile app, I want 401 responses to include `WWW-Authenticate: Bearer`, so that HTTP client interceptors recognise them as auth challenges.
13. As a mobile app, I want `/health` to stay public, so that monitoring and connectivity checks work without a token.
14. As a mobile app user, I want predictions to work exactly as before after the app signs in silently, so that auth changes nothing I can see.
15. As the service operator, I want `/predict` to reject calls with no valid access token, so that only app installs that went through auth can use the model.
16. As the service operator, I want checking an access token to need no database query, so that protected endpoints get no extra latency or DB load.
17. As the service operator, I want refresh tokens stored only as SHA-256 hashes, so that a leaked database dump cannot be used to refresh sessions.
18. As the service operator, I want a refresh token that was already used to revoke every token of its installation when it appears again, so that a stolen refresh token stops working as soon as the thief or the real app uses it.
19. As the service operator, I want concurrent refresh requests with the same token to run one after another, so that two parallel requests cannot both rotate the same token.
20. As the service operator, I want an expired refresh token to be refused without revoking anything else, so that normal expiry is never mistaken for theft.
21. As the service operator, I want a revoked refresh token to always be refused, so that revocation is final.
22. As the service operator, I want 401 responses not to say which check failed (unknown, expired, rotated, revoked, bad signature, wrong type), so that attackers learn nothing from them.
23. As the service operator, I want the JWT secret to come from the environment (`.env`), so that it never sits in the repository.
24. As the service operator, I want the service to refuse to start if the JWT secret is missing or shorter than 32 bytes, so that it never runs with a weak or empty key.
25. As the service operator, I want the access and refresh token lifetimes to be settings, so that I can change them without a code change.
26. As the service operator, I want expired refresh tokens deleted every day at 00:00 UTC, so that the token table doesn't grow forever.
27. As the service operator, I want installations with no tokens left deleted in the same cleanup, so that dead identities don't pile up.
28. As the service operator, I want the cleanup to also run once when the service starts, so that a restart just before midnight doesn't skip a day.
29. As the service operator, I want an error in the cleanup to be logged without stopping the schedule, so that one bad run doesn't turn cleanup off silently.
30. As the service operator, I want the cleanup task to stop cleanly on shutdown, so that the service shuts down without hanging or printing errors.
31. As the service operator, I want revoked refresh tokens kept until they expire, so that reuse of them is still caught during their lifetime.
32. As the service operator, I want the token table to record both when a token was rotated and when it was revoked, so that I can tell normal use from a theft response when debugging.
33. As a developer, I want the token logic to take the current time as a parameter, so that tests can check expiry and cleanup without sleeping.
34. As a developer, I want the auth code in its own module with its own router, so that it stays separate from prediction code.
35. As a developer, I want the new tables to be created by the existing `create_all` startup step, so that no migration tool is needed.
36. As a developer, I want `JWT_SECRET` in `.env.example` and the compose file, so that local setup and `docker compose up` keep working.

## Implementation Decisions

### Vocabulary

- **Installation**: one install of the mobile app on one device. It is the only identity in the system. The word is *installation*, never "installment".
- **Access token**: a short-lived JWT proving that a request comes from an installation.
- **Refresh token**: a long-lived opaque secret that can be exchanged once for a new token pair.
- **Rotation**: exchanging a refresh token for a new pair. Afterwards the old token is marked rotated.
- **Revocation**: forcibly invalidating tokens after reuse has been detected. It is final.

### Modules

- **Auth module (new)**:
  - an `/auth` router with `POST /auth/anonymous` and `POST /auth/refresh`;
  - the token functions: issue a pair, refresh, verify an access token;
  - a `CurrentInstallation` FastAPI dependency that reads the bearer token and returns the installation id;
  - the cleanup function and the scheduler loop that runs it.

  All logic that depends on time takes `now` as an explicit parameter. The router reads the real clock.
- **DB module (changed)**: two new SQLAlchemy models, `Installation` and `RefreshToken`, on the existing declarative `Base`. They are created by the existing `init_db` / `create_all`. The `images` table does not change.
- **Settings (changed)**: new fields `jwt_secret` (required, at least 32 bytes, checked at startup), `access_token_ttl` (`timedelta`, default 15 min) and `refresh_token_ttl` (`timedelta`, default 30 days).
- **App (changed)**: `lifespan` builds the auth configuration from settings, starts the cleanup task (one run straight away, then daily at 00:00 UTC) and cancels it on shutdown. The auth router is mounted next to the existing router.
- **API (changed)**: `/predict` depends on `CurrentInstallation`. Its behaviour does not change otherwise. Uploads are **not** linked to installations.
- **Deployment config (changed)**: `JWT_SECRET` added to `.env.example` and to the `app` service in docker compose.
- **Dependencies**: add PyJWT.

### Schema

- `installations`
  - `id`: UUID primary key, generated by the server (UUID4)
  - `created_at`: timestamptz
- `refresh_tokens`
  - `id`: primary key
  - `installation_id`: FK to `installations.id`, `ON DELETE CASCADE`
  - `token_hash`: SHA-256 hex digest of the token, unique and indexed
  - `created_at`: timestamptz
  - `expires_at`: timestamptz
  - `rotated_at`: nullable timestamptz, set when the token is exchanged for a new pair
  - `revoked_at`: nullable timestamptz, set when reuse detection revokes the installation's tokens

There is no `replaced_by` link and no `deleted_at` column. Cleanup deletes rows outright.

### Tokens

- **Access token**: a JWT signed with HS256 using `jwt_secret`. Claims: `sub` (the installation id as a string), `iat`, `exp` (`iat` + `access_token_ttl`) and `type` (`"access"`). Verification checks the signature, `exp` and `type == "access"`. It never queries the database, so revocation reaches access tokens only when they expire (at most 15 minutes).
- **Refresh token**: `secrets.token_urlsafe(32)`. Only its SHA-256 hash is stored, and the plaintext goes back to the client exactly once.

### API contract

- `POST /auth/anonymous`
  - Request: no body.
  - Effect: creates an installation and a refresh token row.
  - Response 200: `{access_token, refresh_token, token_type: "bearer", expires_in, installation_id}`, where `expires_in` is the access token lifetime in seconds.
- `POST /auth/refresh`
  - Request: JSON body `{refresh_token}`.
  - Response 200: the same shape as `/auth/anonymous`, with a new access token and a new refresh token for the same installation.
  - Response 401: see the refresh logic below.
- Protected endpoints (`/predict`) require `Authorization: Bearer <access_token>`.
- Public endpoints: `/health`, `/auth/anonymous`, `/auth/refresh`.
- Every auth failure (missing or malformed header, bad signature, expired or wrong-type access token, unknown, expired, rotated or revoked refresh token) returns **401** with `WWW-Authenticate: Bearer` and the same generic message.

### Refresh logic

The token row is looked up by hash and locked with `SELECT … FOR UPDATE`, so concurrent refreshes with the same token run one after another. Then the first matching case applies:

1. No row matches the hash → 401.
2. `revoked_at` is set → 401.
3. `rotated_at` is set (the token is being reused) → set `revoked_at = now` on every token of the installation that is not yet revoked, commit, 401.
4. `expires_at <= now` → 401. Nothing is revoked.
5. Otherwise → set `rotated_at = now`, insert a new refresh token with `expires_at = now + refresh_token_ttl`, sign a new access token, and return 200.

There is **no grace window**. If the response to a refresh is lost and the client retries with the old token, case 3 applies and the installation is revoked. The app recovers by calling `/auth/anonymous` again. This is a deliberate choice and can be revisited if it causes problems in practice.

### Cleanup

One transaction:

1. Delete refresh tokens with `expires_at < now`.
2. Delete installations with no refresh tokens left.

The cleanup runs as a background asyncio task started in `lifespan`. It runs once at startup, then sleeps until the next 00:00 UTC, runs again, and repeats. Exceptions are logged and do not end the loop. The task is cancelled on shutdown. This assumes a single app process. With several workers, each one would run its own cleanup, which is harmless but wasteful.

## Testing Decisions

- **Good tests** check behaviour you can see from outside: HTTP status codes and response bodies, which tokens are accepted, and what is left in the database after cleanup. They don't assert on private helpers, hash values or exact SQL.
- **Seam 1: the auth module's token functions.** Tested against a real Postgres through the existing testcontainers session fixture, with `now` passed in. Cases:
  - issuing creates an installation and a usable refresh token;
  - refresh returns a new pair, and the old token can't be used again;
  - reusing a rotated token returns 401 and revokes every token of the installation, including the newest one;
  - an expired token returns 401 and revokes nothing;
  - a revoked token returns 401;
  - an unknown token returns 401;
  - cleanup deletes expired tokens, deletes installations with no tokens left, and keeps installations that still have a valid token.
- **Seam 2: the HTTP API** through `httpx.ASGITransport` on the FastAPI app. Cases:
  - `/auth/anonymous` returns the documented shape;
  - `/auth/refresh` succeeds and rotates;
  - `/predict` without a token, with a malformed token, with a token signed by another secret, or with an expired access token returns 401 with `WWW-Authenticate: Bearer`;
  - `/predict` with a valid token gets past auth;
  - `/health` needs no token.

  Expired access tokens are built by signing with a past `iat`, with no sleeping.
- **Settings validation**: startup fails if the secret is missing or shorter than 32 bytes.
- **Prior art**: the database test module (a testcontainers Postgres fixture with a per-test rolled-back transaction) for seam 1. The existing pytest-asyncio and pytest-httpx setup for seam 2.
- Not tested: the scheduler's timing loop (sleeping until midnight). Its body is the cleanup function, which seam 1 covers.

## Out of Scope

- Rate limiting `/auth/anonymous` and other endpoints. This is the next step and will be built with Redis.
- A grace window for retried refreshes.
- Logout or explicit revocation endpoints.
- Linking uploaded images to installations.
- User accounts, passwords, or linking several installations to one person.
- Asymmetric signing (RS256/EdDSA), key rotation, and `iss`/`aud` claims.
- Revoking access tokens before they expire (denylists).
- Database migrations (Alembic). New tables come from `create_all`.
- Coordinating the cleanup across several workers or replicas.

## Further Notes

- After a theft-revocation, the next refresh from the real app also fails, so that install starts over as a new installation. This is acceptable because nothing valuable is tied to an installation yet.
- The 15-minute access token lifetime is the upper limit on how long a revoked installation can keep calling `/predict`.
- Reuse detection only works while the rotated token row exists, which is until it expires. Cleanup never deletes a token before `expires_at`.
