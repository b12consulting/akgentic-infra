# akgentic-infra

[![CI](https://github.com/b12consulting/akgentic-infra/actions/workflows/ci.yml/badge.svg)](https://github.com/b12consulting/akgentic-infra/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/gpiroux/73f98d6bf131b998029a9d28a0007614/raw/coverage.json)](https://github.com/b12consulting/akgentic-infra/actions/workflows/ci.yml)

**Status:** Beta — community tier complete; department and enterprise tiers implemented in the sibling `akgentic-infra-department` and `akgentic-infra-enterprise` packages.

## What is akgentic-infra?

Infrastructure backend for the [Akgentic](https://github.com/b12consulting/akgentic-framework) platform (open-source bundle). It provides protocol abstractions that decouple the server and CLI from any specific deployment model, plus a complete set of community-tier implementations for single-process deployment. The department (`akgentic-infra-department`, Docker Compose) and enterprise (`akgentic-infra-enterprise`, Kubernetes/Dapr) tiers implement these same protocols for distributed deployment.

## Three-Tier Architecture

| Capability        | Community              | Department                    | Enterprise                         |
|-------------------|------------------------|-------------------------------|------------------------------------|
| Auth              | `NoAuth` (anonymous)   | OAuth2 + API key              | OAuth2 + API key + SSO + RBAC      |
| Placement         | `LocalPlacement`       | `HttpPlacement`               | `DaprPlacement` (LabelMatch → Weighted → ZoneAware) |
| Worker lifecycle  | `LocalWorkerHandle`    | `HttpWorkerHandle`            | `DaprWorkerHandle`                 |
| Team interaction  | `LocalTeamHandle`      | `HttpTeamHandle`              | `RemoteTeamHandle`                 |
| Runtime cache     | `LocalRuntimeCache`    | worker `LocalRuntimeCache` + server `HttpRuntimeCache` (no-op) | worker `LocalRuntimeCache` + server `RemoteRuntimeCache` (no-op) |
| Persistence       | `YamlEventStore` (default), `MongoEventStore` or `NagraEventStore` (PostgreSQL) | MongoDB                       | MongoDB + Dapr State               |
| Health monitoring | None (single process)  | `RedisHealthMonitor`          | `DaprHealthMonitor`                |
| Recovery          | None (single process)  | `MarkStoppedRecovery`         | `AutoRestoreRecovery` / `NotifyOnlyRecovery` |
| Channels          | `YamlChannelRegistry` (default), `MongoChannelRegistry` or `PostgresChannelRegistry`, per persistence backend | `MongoChannelRegistry`        | `DaprChannelRegistry`              |
| Worker discovery  | N/A (same process)     | HTTP via Redis-registered URLs| Dapr service invocation            |
| Observability     | Logfire (direct)       | Logfire (direct)              | Logfire + OTel Collector           |
| Workspace storage | Local filesystem       | Docker named volume           | NFS / EFS                          |

> **Auth row — one contract, per-tier dispatch.** The per-tier glosses above name only what differs (the *credential sources* a tier accepts). All three tiers implement the **same** async `AuthStrategy.resolve_request_user` contract that `akgentic-infra` owns; community's is a trivial anonymous resolver. The contract, the shared `RequireAuth` enforcement middleware, and the `require_team_access` resource-ownership gate are documented in [Authentication contract & enforcement](#authentication-contract--enforcement) (per ADR-034) — this README is the canonical source; department / enterprise docs point here.

### Community (single process)

```mermaid
graph TB
    subgraph "Single Process"
        API[FastAPI Server]
        SVC[TeamService]
        NA["NoAuth<br/>&lt;AuthStrategy&gt;"]
        CAT[Catalog API<br/>YAML backend]
        LP["LocalPlacement<br/>&lt;PlacementStrategy&gt;"]
        LWH["LocalWorkerHandle<br/>&lt;WorkerHandle&gt;"]
        LRC["LocalRuntimeCache<br/>&lt;RuntimeCache&gt;"]
        TM[TeamManager]
        AS[ActorSystem]
        YE[YamlEventStore]
        PS["PersistenceSubscriber<br/>&lt;EventSubscriber&gt;"]
        TS["TelemetrySubscriber<br/>&lt;EventSubscriber&gt;"]
        ICD["ChannelDispatcher<br/>&lt;EventSubscriber&gt;"]
        ESS["EventStreamSubscriber<br/>&lt;EventSubscriber&gt;"]
        LES["LocalEventStream<br/>&lt;EventStream&gt;"]
        DCR["DefaultChannelRouter<br/>&lt;ChannelRouter&gt;"]
        YCR["YamlChannelRegistry<br/>&lt;ChannelRegistry&gt;"]
    end

    subgraph Clients [" "]
        direction LR
        FE[Angular Frontend<br/>browser]
        CLI[ak-infra CLI]
    end

    FE -->|REST + WS| API
    CLI -->|REST + WS| API
    API --> NA
    API --> SVC
    API --> CAT
    API -->|/webhook| DCR
    API -->|WS: read stream| LES
    SVC --> LP
    SVC --> LWH
    SVC --> LRC
    LP --> TM
    LWH --> TM
    TM --> AS
    TM --> YE
    AS --> PS
    AS --> TS
    AS --> ICD
    AS --> ESS
    ESS --> LES
    PS --> YE
    DCR --> SVC
    DCR --> YCR

    style FE fill:#4CAF50,color:white
    style API fill:#2196F3,color:white
    style SVC fill:#FF9800,color:white
    style TM fill:#FF9800,color:white
    style LES fill:#F44336,color:white
```

**After a restart, teams are restored on request.** The server process is this tier's only worker, so its teams' actors stop with it while the store still records them `RUNNING`. `wire_community()` marks those teams `STOPPED` and resumes none, and `POST /teams/{team_id}/restore` brings one back. The department tier does the same for a dead worker's teams; the enterprise tier also revives a team on its next message.

### Department (Docker Compose)

```mermaid
graph TB
    subgraph Clients [" "]
        direction LR
        FE[Angular Frontend<br/>browser]
        CLI[ak-infra CLI]
    end

    subgraph "Server Container"
        SRV[FastAPI Server<br/>stateless]
        SVC_S[TeamService]
        AUTH["OAuth2 + API Key<br/>&lt;AuthStrategy&gt;"]
        PS_SRV["HttpPlacement<br/>&lt;PlacementStrategy&gt;"]
        HM["RedisHealthMonitor<br/>&lt;HealthMonitor&gt;"]
        RP["MarkStoppedRecovery<br/>&lt;RecoveryPolicy&gt;"]
        RWH["HttpWorkerHandle<br/>&lt;WorkerHandle&gt;"]
        RES_R["RedisEventStream<br/>&lt;EventStream&gt;"]
        CAT[Catalog API<br/>MongoDB backend]
    end

    subgraph "Worker 1"
        W1_API[FastAPI Worker]
        W1_LWH["LocalWorkerHandle<br/>&lt;WorkerHandle&gt;"]
        W1_TM[TeamManager]
        W1_AS[ActorSystem]
        W1_HB[Heartbeat Loop]
        W1_PS["PersistenceSubscriber<br/>&lt;EventSubscriber&gt;"]
        W1_RSS["RedisStreamSubscriber<br/>&lt;EventSubscriber&gt;"]
        W1_RES["RedisEventStream<br/>&lt;EventStream&gt;"]
        W1_TS["TelemetrySubscriber<br/>&lt;EventSubscriber&gt;"]
        W1_ICD["ChannelDispatcher<br/>&lt;EventSubscriber&gt;"]
    end

    subgraph "Infrastructure"
        MONGO[(MongoDB)]
        REDIS[("Redis<br/>controller:{team_id}:events")]
    end

    %% Clients → Server
    FE -->|REST + WS| SRV
    CLI -->|REST + WS| SRV

    %% Server-internal wiring
    SRV --> AUTH
    SRV --> SVC_S
    SRV --> CAT
    SRV -->|WS: subscribe| RES_R
    SVC_S -->|create| PS_SRV
    SVC_S -->|stop / delete / resume / get| RWH
    HM -->|expired workers| RP

    %% Server → Worker
    PS_SRV -->|POST /teams create| W1_API
    RWH -->|HTTP proxy| W1_API

    %% Worker-internal wiring
    W1_API -->|stop / delete / resume| W1_LWH
    W1_API -->|create| W1_TM
    W1_LWH --> W1_TM
    W1_TM --> W1_AS
    W1_AS --> W1_PS
    W1_AS --> W1_RSS
    W1_AS --> W1_TS
    W1_AS --> W1_ICD
    W1_RSS -->|append| W1_RES

    %% → Infrastructure
    CAT --> MONGO
    W1_PS --> MONGO
    RES_R -->|XREAD / XRANGE| REDIS
    W1_RES -->|XADD| REDIS
    PS_SRV -->|find worker| REDIS
    RWH -->|locate team| REDIS
    HM -->|check heartbeat| REDIS
    W1_HB -->|heartbeat TTL| REDIS

    style FE fill:#4CAF50,color:white
    style SRV fill:#2196F3,color:white
    style SVC_S fill:#FF9800,color:white
    style W1_API fill:#FF9800,color:white
    style MONGO fill:#4CAF50,color:white
    style REDIS fill:#F44336,color:white
    style RES_R fill:#F44336,color:white
    style W1_RES fill:#F44336,color:white
```

### Enterprise (Kubernetes / Dapr)

```mermaid
graph TB
    subgraph "Ingress"
        ING[Ingress Controller<br/>TLS]
    end

    subgraph "Server Pod"
        SRV[FastAPI Server<br/>stateless]
        SVC_E[TeamService]
        AUTH["OAuth2 + API Key + SSO + RBAC<br/>&lt;AuthStrategy&gt;"]
        CAT[Catalog API<br/>MongoDB backend]
        PS_SRV["DaprPlacement · LabelMatch / Weighted / ZoneAware<br/>&lt;PlacementStrategy&gt;"]
        RWH_E["DaprWorkerHandle<br/>&lt;WorkerHandle&gt;"]
        DSR[DaprStateServiceRegistry]
        HM_E["DaprHealthMonitor<br/>&lt;HealthMonitor&gt;"]
        RP_E["AutoRestoreRecovery<br/>&lt;RecoveryPolicy&gt;"]
        DES_R["DaprEventStream<br/>&lt;EventStream&gt;"]
        SRV_DAPR[Dapr Sidecar]
    end

    subgraph "Worker Pod 1"
        W1_API[FastAPI Worker]
        W1_TM[TeamManager]
        W1_AS[ActorSystem]
        W1_PS["PersistenceSubscriber<br/>&lt;EventSubscriber&gt;"]
        W1_DSS["DaprStreamSubscriber<br/>&lt;EventSubscriber&gt;"]
        W1_DES["DaprEventStream<br/>&lt;EventStream&gt;"]
        W1_TS["TelemetrySubscriber<br/>&lt;EventSubscriber&gt;"]
        W1_ICD["ChannelDispatcher<br/>&lt;EventSubscriber&gt;"]
        W1_DAPR[Dapr Sidecar]
    end

    subgraph "Worker Pod N"
        WN_API[FastAPI Worker]
        WN_DAPR[Dapr Sidecar]
    end

    subgraph "Infrastructure"
        MONGO[(MongoDB)]
        OTEL[OTel Collector]
    end

    subgraph "Dapr Components"
        PUBSUB["Pub/Sub<br/>Redis / NATS / Kafka"]
        STATE[State Store<br/>Redis / PostgreSQL / Cosmos DB]
    end

    ING --> SRV
    SRV --> AUTH
    SRV --> SVC_E
    SRV --> CAT
    SVC_E -->|create| PS_SRV
    SVC_E -->|stop / delete / resume / get| RWH_E
    PS_SRV --> DSR
    DSR --> SRV_DAPR
    RWH_E --> SRV_DAPR
    SRV_DAPR -->|invoke POST /teams create| W1_DAPR
    SRV_DAPR -->|invoke POST /teams create| WN_DAPR
    SRV_DAPR -->|invoke stop / delete / resume / get| W1_DAPR
    SRV_DAPR --> STATE
    SRV -->|WS: subscribe| DES_R
    DES_R -->|subscribe| SRV_DAPR
    HM_E -->|check health| SRV_DAPR
    HM_E -->|expired workers| RP_E
    W1_DAPR --> W1_API
    WN_DAPR --> WN_API
    W1_API --> W1_TM
    W1_TM --> W1_AS
    W1_AS --> W1_PS
    W1_AS --> W1_DSS
    W1_AS --> W1_TS
    W1_AS --> W1_ICD
    W1_PS --> MONGO
    W1_DSS -->|append| W1_DES
    W1_DES -->|publish| W1_DAPR
    W1_DAPR --> PUBSUB
    W1_TS --> OTEL
    CAT --> MONGO

    style ING fill:#9C27B0,color:white
    style SRV fill:#2196F3,color:white
    style SVC_E fill:#FF9800,color:white
    style W1_API fill:#FF9800,color:white
    style WN_API fill:#FF9800,color:white
    style MONGO fill:#4CAF50,color:white
    style PUBSUB fill:#F44336,color:white
    style STATE fill:#F44336,color:white
    style DES_R fill:#F44336,color:white
    style W1_DES fill:#F44336,color:white
    style OTEL fill:#607D8B,color:white
    style SRV_DAPR fill:#E91E63,color:white
    style W1_DAPR fill:#E91E63,color:white
    style WN_DAPR fill:#E91E63,color:white
```

## Source Layout

```
src/akgentic/infra/
  protocols/          Protocol definitions (the contracts)
    auth.py             AuthStrategy
    authz.py            TeamAccessPolicy
    placement.py        PlacementStrategy
    worker_handle.py    WorkerHandle
    team_handle.py      TeamHandle
    runtime_cache.py    RuntimeCache
    channels.py         ChannelAdapter, ChannelParser, ChannelRouter, ChannelRegistry(ReadSync)
    event_stream.py     EventStream, StreamReader
    health.py           HealthMonitor
    recovery.py         RecoveryPolicy
    workspace_deletion.py  WorkspaceDeletionPolicy
  adapters/           Protocol implementations
    community/          Single-process adapters (NoAuth, LocalPlacement, etc.)
    shared/             Tier-agnostic adapters (Telegram, telemetry, WebSocket)
  server/             FastAPI application
    routes/             REST, WebSocket, and webhook routes
    services/           TeamService (tier-agnostic orchestrator)
    settings.py         Pydantic-settings configuration classes
    state_keys.py       Typed app.state key declarations (server tier)
    assembly.py         AppModule (the module contract), BaseAppModule, build_app
    app.py              Application factory (create_app)
  cli/                Typer-based CLI (ak-infra)
    auth/token_provider.py  TokenProvider (bearer-token contract), OidcTokenProvider
  utils.py            StateKey[T] — typed app.state handle factory
  wiring.py           Dependency injection — wires adapters into services
  worker/             Worker module (planned for department/enterprise tiers)
    state_keys.py       Typed app.state key declarations (worker tier)
```

## Quick Start

**1. Start the server** (from the `akgentic-framework` root):

```python
# src/infra_server.py
from pathlib import Path
import uvicorn
from akgentic.infra.server.app import create_app
from akgentic.infra.server.settings import CommunitySettings
from akgentic.infra.wiring import wire_community

settings = CommunitySettings(catalog_path=Path("./src/catalog"))
services = wire_community(settings)
app = create_app(services, settings)

if __name__ == "__main__":
    uvicorn.run(app, host=settings.host, port=settings.port, timeout_graceful_shutdown=1)
```

```bash
python src/infra_server.py
```

**2. Connect with the CLI** (in a second terminal):

```bash
# Create a team from the catalog and open the chat TUI
ak-infra chat --create agent-team
```

## Protocols

These are the contracts a tier implements. Every one is a `typing.Protocol`, so any class with the right members satisfies it structurally — but **every implementation in this package declares the protocol as an explicit base, and a tier implementation must do the same**:

```python
from akgentic.team.ports import EventStore

class MongoEventStore(EventStore):   # never `class MongoEventStore:`
    ...
```

Explicit inheritance costs nothing at runtime and buys three things. The dependency is visible to AST tooling — import graphs, impact analysis, dead-code sweeps — instead of being inferable only by comparing member names. mypy checks every override's signature against the contract at definition time, not at the one call site that happens to pass the instance. And a member the implementation forgot makes the class abstract, so mypy rejects its instantiation; without the base, the orchestrator silently skips the missing hook and the gap reads as working code. The one class that cannot inherit a Protocol is a Pydantic `BaseModel` (its metaclass conflicts with `Protocol`'s); no implementation in this package is one, and a tier that needs one should wrap the model rather than make it the implementor.

### Infra-owned protocols

Files are under `src/akgentic/infra/protocols/` unless a path is given. The **Used in** column is the role in the distributed (department / enterprise) tiers; in the community tier the server and worker run in a single process.

| Protocol                  | File                        | Abstracts                                                                 | Community implementation                                       | Used in |
|---------------------------|-----------------------------|---------------------------------------------------------------------------|----------------------------------------------------------------|---------|
| `PlacementStrategy`       | `placement.py`              | Worker selection and team creation / resumption                           | `LocalPlacement` (`adapters/community`)                        | Server |
| `WorkerHandle`            | `worker_handle.py`          | Team stop / delete / get / metadata update / stop-all                     | `LocalWorkerHandle` (`adapters/community`)                     | Both — server-side remote handle delegates to the worker's local handle |
| `TeamHandle`              | `team_handle.py`            | Send messages, route human input                                          | `LocalTeamHandle` (`adapters/community`)                       | Both — server-side remote handle delegates to the worker's local handle |
| `RuntimeCache`            | `runtime_cache.py`          | Map team IDs to live `TeamHandle` instances                               | `LocalRuntimeCache` (`adapters/community`)                     | Both — real cache on the worker, stateless no-op resolver on the server |
| `AuthStrategy`            | `auth.py`                   | Async `resolve_request_user(connection) -> RequestUser` (raises 401) + `get_auth_routes` — see [Authentication contract & enforcement](#authentication-contract--enforcement) | `NoAuth` (`adapters/community`)                                | Server |
| `TeamAccessPolicy`        | `authz.py`                  | Per-team authorization: list filters plus `can_*` checks for create / get / stop / delete / restore / update-metadata; all async so a tier may consult an RBAC store | `OwnerOrAdminPolicy` (`adapters/shared`) — allow iff owner or `admin` role | Server |
| `WorkspaceDeletionPolicy` | `workspace_deletion.py`     | *May this workspace tree go with the team?* — one sync `may_delete(ctx)` called from `TeamService.delete_team` | `TeamTreeOnlyPolicy` (`adapters/shared`) — the team's own `_team/<team_id>` tree, nothing else | Server |
| `ChannelAdapter`          | `channels.py`               | Outbound message delivery to external channels                            | `TelegramChannelAdapter` (`adapters/shared`)                   | Worker — runs in the orchestrator's actor thread |
| `ChannelRouter`| `channels.py`               | Decide what one inbound channel message does — see [Interaction channels](#interaction-channels) | `DefaultChannelRouter` (`adapters/shared`)                     | Server |
| `ChannelParser`           | `channels.py`               | Parse channel-specific webhook payloads                                   | `TelegramChannelParser` (`adapters/shared`)                    | Server |
| `ChannelRegistry`         | `channels.py`               | Bind one channel conversation to one agent of one team (async read/write) | `YamlChannelRegistry` (`adapters/community`), `MongoChannelRegistry` (`adapters/shared`), `PostgresChannelRegistry` (`adapters/shared`) | Both — async reads/writes on the server, `find_binding_sync` on the worker |
| `ChannelRegistryReadSync` | `channels.py`               | The sync read face of `ChannelRegistry` — `find_binding_sync`, answered from an in-process index or one indexed point read (never a scan, never async I/O) because the outbound path runs in an actor thread with no event loop | satisfied by every `ChannelRegistry` (it extends this) | Worker |
| `EventStream`             | `event_stream.py`           | Tier-agnostic event streaming with replay and fan-out                     | `LocalEventStream` (`adapters/community`)                      | Both — worker appends, server reads / fans out |
| `StreamReader`            | `event_stream.py`           | Cursor-based blocking reader for a team's event stream                    | `LocalStreamReader` (`adapters/community`)                     | Server — read side of the WebSocket fan-out |
| `HealthMonitor`           | `health.py`                 | Worker liveness detection                                                 | none — single process. Department `RedisHealthMonitor`, enterprise `DaprHealthMonitor` | Server |
| `RecoveryPolicy`          | `recovery.py`               | Recovery behavior on worker failure                                       | none — single process. Department `MarkStoppedRecovery`, enterprise `AutoRestoreRecovery` | Server |
| `AppModule`               | `server/assembly.py`        | The module contract `create_app` composes: routes, middleware, allowlist, exception handlers, state, lifespan — see [Assembling a server from modules](#assembling-a-server-from-modules) | `BaseAppModule` (no-op defaults; subclass it, never implement the Protocol by hand) | Server |
| `TokenProvider`           | `cli/auth/token_provider.py`| Source of bearer tokens for authenticated CLI requests — `get_access_token()` on every outgoing call | `OidcTokenProvider` (device-code + refresh)                    | CLI |

### Framework protocols the tier wires

These are defined in the framework packages, not in infra, but a tier chooses or writes their implementation in its wiring. The same inheritance rule applies: a tier's `MongoEventStore` declares `EventStore` as a base.

| Protocol          | Defined in                                        | Abstracts                                                   | Community implementation                                                                 | Wired at |
|-------------------|---------------------------------------------------|-------------------------------------------------------------|------------------------------------------------------------------------------------------|----------|
| `EventStore`      | `akgentic.team.ports`                             | Durable storage for events, team process state, agent state | `YamlEventStore`, or `MongoEventStore` / `NagraEventStore` with `AKGENTIC_PERSISTENCE_BACKEND=mongo` / `postgres` (`akgentic-team`) | `persistence.py` via `wiring.py` |
| `ServiceRegistry` | `akgentic.team.ports`                             | Which worker instances are live and which teams each hosts  | `NullServiceRegistry` (`akgentic-team`)                                                  | `wiring.py` |
| `EntryRepository` | `akgentic.catalog.repositories.base`              | Storage backend for unified catalog `Entry` rows            | `YamlEntryRepository`, or `MongoEntryRepository` / `PostgresEntryRepository` with `AKGENTIC_PERSISTENCE_BACKEND=mongo` / `postgres` (`akgentic-catalog`) | `persistence.py` via `wiring.py` |
| `LibraryStore`    | `akgentic.tool.library`                           | Storage of the users' memories and skills, registered once per process | `YamlLibraryStore`, or `MongoLibraryStore` / `PostgresLibraryStore` with `AKGENTIC_PERSISTENCE_BACKEND=mongo` / `postgres` (`akgentic-tool`) | `persistence.py` via `wiring.py` |
| `EventSubscriber` | `akgentic.core.orchestrator`                      | Orchestrator lifecycle and message hooks                    | `TelemetrySubscriber`, `EventStreamSubscriber`, `ChannelDispatcher`, `RuntimeCacheEvictionSubscriber` (`adapters/shared`) | `wiring.py` → `TeamManager(subscribers=...)` |

## Server Architecture

The server is built around a tier-agnostic `TeamService` that delegates all infrastructure concerns to protocol implementations. `wire_community()` builds the fully wired service container, and `create_app()` composes the app from an ordered list of modules over it — see [Assembling a server from modules](#assembling-a-server-from-modules).

### Assembling a server from modules

The app is an **explicit ordered list of `AppModule`s** composed by the `build_app` builder (`server/assembly.py`) — no module or tier ever touches the `FastAPI` object directly. Full mechanism semantics live in the architecture shard `_bmad-output/akgentic-infra/architecture/09-app-assembly.md`; this section carries the operational rules for authoring a module and declaring a tier.

**The six contribution verbs** — the closed vocabulary a module alters the app through:

- `contribute_routes()` — pre-built `APIRouter`s (with their router-level dependencies), mounted in module-list order; the earlier module wins a path collision. Shadowing must be declared by that winner: the earlier `RouteSpec` lists the shadowed `"METHOD /path"` in its `overrides` tuple, or the build raises `RouteCollisionError`.
- `contribute_middleware(context)` — `MiddlewareSpec`s carrying a class, a layer ordinal, and config-only options; `context.allowlist` is the merged allowlist of all modules.
- `contribute_allowlist()` — paths this module needs reachable without an authenticated principal.
- `contribute_exception_handlers()` — `ExceptionHandlerSpec`s, or `ExceptionHandlerRegistrar`s wrapping a package's own registration helper.
- `contribute_state()` — build-time `StateEntry` contributions (`KEY.entry(value)`), applied by the builder so they are readable without a lifespan.
- `lifespan(app)` — the module's startup/shutdown context; startup runs in module-list order, shutdown in reverse.

A module that needs anything else is a contract-change discussion, not a workaround. Subclass `BaseAppModule` and override only what you contribute.

**The layer table.** Middleware position is a declared layer ordinal — lower is outermost — never a registration order:

| Ordinal | Layer | Typical occupant |
|---|---|---|
| 50 | OBSERVABILITY | OTel instrumentation |
| 100 | TRANSPORT | CORS |
| 200 | PROXY | proxy-header rewriting |
| 300 | SESSION | session decode |
| 400 | IDENTITY | RequireAuth |
| 500 | POLICY | PayloadLimit 510, SignatureVerification 520, CallerVerification 530, RateLimit 540, ContentSecurity 550, Idempotency 560, BackPressure 570 |
| 600 | APPLICATION | admin-catalog mutation log |
| 700 | EXTENSION | third-party client middleware — innermost |

**Module authoring rules:**

- Classes are named `<Thing>Module`, one concern per module; `name` is the kebab-case slug, unique per composition.
- New module-owned `app.state` keys are named `<module>_<noun>` (the legacy community key names are grandfathered).
- `MiddlewareSpec.options` is **config-only**: settings values and pure callables, never a live service.
- A middleware's runtime collaborators travel via a `StateKey` slot: the producing module lists the key in `provides_state` (lifespan-populated) or contributes it via `contribute_state` (build-time), the middleware names it in `requires_state` and resolves it per request. One key, one producer — the builder rejects duplicates at build time and verifies population at the end of startup.

**The tier-list pattern.** A tier is an explicit ordered module list — the order IS the composition — handed to `create_app(services, settings, modules=[…])`. The community server:

```python
from akgentic.infra import wire_community
from akgentic.infra.server import CommunitySettings, create_app

settings = CommunitySettings()
services = wire_community(settings)      # fully wired container — nothing left to bind
app = create_app(services, settings)     # modules=None → server_modules(services, settings)
```

`modules` is read for **truthiness**, not `is not None`: a falsy value — `None` *or* `[]` — selects the community composition, so `modules=[]` builds the community app rather than an empty one.

And the tier-shaped variant, extending the same base — splice into the tier's own list rather than retyping it:

```python
from akgentic.infra.server import server_modules

app = create_app(
    services,
    settings,
    modules=[*server_modules(services, settings), MyTierModule()],
)
```

#### Extending a tier from your own package

`server_modules(services, settings) -> list[AppModule]` is public API: it returns **the tier's canonical composition in canonical order**, so a package in a repository the framework does not own adds its own modules without retyping or forking the tier. A retyped copy drifts silently at the next upgrade — nothing tells you the tier grew a sixth module — which is exactly what this replaces. Full mechanism and rationale: *Extending the app from a client package* in the framework's app-assembly architecture shard (`_bmad-output/akgentic-infra/architecture/09-app-assembly.md`, which lives in the akgentic workspace rather than in this package).

**Import from two places only.** `akgentic.infra.server` is the module-authoring surface — the contract types, the spec models, the band anchors, `server_modules`, `build_manifest` / `manifest_delta`, the assembly errors, `get_request_user` / `RequestUser`, `RequireAuthMiddleware` (contribute it at `IDENTITY` so a client module's routes get the stock authentication) and `MAX_PAGE_SIZE` (the page-size ceiling `TeamService` enforces). `akgentic.infra` carries the deployment entrypoints (`wire_community`, `create_app`, `create_server_app`, `configure_process`) and the access-policy names a client policy is written against: `TeamAccessPolicy` with its parameter and return types `TeamAccessContext`, `UserAccessContext` and `TeamListFilter`, and `OwnerOrAdminPolicy`, the stock policy a client narrows by subclassing (also importable from `akgentic.infra.protocols` and `akgentic.infra.adapters` respectively). Anything reachable only at a deeper path (`…server.assembly`, `…server.app`, `…server.modules`, `…server.auth`) is internal and may move without notice; note in particular that `server_modules` is **not** re-exported from the package root, so `from akgentic.infra import server_modules` is an `ImportError`.

**The repo shape.** An ordinary package with the same bootstrap shape as every tier:

```
acme-akgentic-server/                 ← your repo, depends on akgentic-infra
  src/acme_server/
    modules/audit.py                  ← class AcmeAuditModule(BaseAppModule)
    middleware.py                     ← class AcmeAuditMiddleware (plain ASGI)
    settings.py                       ← AcmeSettings(BaseSettings), env_prefix="ACME_"
    app.py                            ← create_server_app()   ← uvicorn --factory target
```

**Your settings — your own model, never fields on `ServerSettings`** (`settings.py`):

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class AcmeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ACME_")

    audit_sink_url: str = "http://localhost:9000/audit"
    audit_sample_rate: float = 1.0
```

**Your module — subclass `BaseAppModule`, never implement the Protocol structurally** (`modules/audit.py`). A subclass inherits a no-op default when the vocabulary gains a seventh verb and keeps composing; a structural implementer silently stops satisfying the contract at that upgrade.

```python
from fastapi import APIRouter, Request

from akgentic.infra.server import (
    EXTENSION,
    BaseAppModule,
    BuildContext,
    MiddlewareSpec,
    RequestUser,
    RouteSpec,
    get_request_user,
)

from acme_server.middleware import AcmeAuditMiddleware
from acme_server.settings import AcmeSettings


class AcmeAuditModule(BaseAppModule):
    name = "acme-audit"

    def __init__(self, settings: AcmeSettings) -> None:
        self._settings = settings

    def contribute_routes(self) -> list[RouteSpec]:
        router = APIRouter(tags=["acme"])

        @router.get("/reports/{report_id}")
        async def read_report(report_id: str, request: Request) -> dict[str, str]:
            user: RequestUser = get_request_user(request)
            return {"report_id": report_id, "requested_by": user.user_id}

        return [RouteSpec(router=router, prefix="/acme")]

    def contribute_middleware(self, context: BuildContext) -> list[MiddlewareSpec]:
        # options is CONFIG ONLY — settings values and pure callables, never a live service.
        return [
            MiddlewareSpec(
                middleware_class=AcmeAuditMiddleware,
                layer=EXTENSION,
                options={
                    "sink_url": self._settings.audit_sink_url,
                    "sample_rate": self._settings.audit_sample_rate,
                },
            )
        ]
```

`get_request_user(conn)` resolves the authenticated principal for a `Request` or a `WebSocket` and returns a `RequestUser` (`user_id`, `email`, `roles`, `scopes`) — never `None`, never raising; on a tier that mounts no identity middleware it falls back to the anonymous default.

**Your bootstrap — splice, do not retype** (`app.py`):

```python
from fastapi import FastAPI

from akgentic.infra import wire_community
from akgentic.infra.server import CommunitySettings, create_app, server_modules

from acme_server.modules.audit import AcmeAuditModule
from acme_server.settings import AcmeSettings


def create_server_app(settings: CommunitySettings | None = None) -> FastAPI:
    settings = settings or CommunitySettings()
    services = wire_community(settings)
    acme = AcmeSettings()
    return create_app(
        services,
        settings,
        modules=[*server_modules(services, settings), AcmeAuditModule(acme)],
    )
```

The example composes the **community** tier, which is the tier whose `server_modules` ships in this package. Per the decision record's migration plan every tier ends up exposing the same name with the same signature — `wire_department` / `wire_enterprise` and their own `server_modules` — so the bootstrap above is the shape everywhere, only the tier package changes.

**Splicing rules:**

- **Adding** → append. A later module can never shadow an earlier route at runtime, so appending can never quietly change stock behaviour; if one of your paths does collide with a framework one, the build says so (below) rather than losing the route silently.
- **Overriding** a stock route → insert your module *before* the module that owns the route, and declare the override on your `RouteSpec`.
- **Middleware placement is never a list position** — the layer ordinal decides. List position is only the tiebreak between equal layers. `EXTENSION` (700) is the documented default for a client module: inside identity, inside policy, inside the application band, so your middleware sees only requests that already passed the identity gate. Any integer is still legal — a signed-webhook verifier that must run *before* identity states its ordinal deliberately, where review can see it.

**Route collisions are a build-time error unless declared.** `build_app` collects every `(method, path)` across the whole composition; where two specs mount the same one, the **earliest** spec — the one that wins at runtime — must list it in `overrides`, or the build raises `RouteCollisionError` naming both modules and the exact entry to add. Accidentally shadowing a framework route fails your build; a framework upgrade that would steal one of your routes fails your build *at upgrade*, instead of changing behaviour in production.

Two entry formats exist and they are **not** the same string:

| Where | Format | Example |
|---|---|---|
| `RouteSpec.overrides` | full mounted path (spec `prefix` included), **one entry per method**, `WS` for websockets | `"DELETE /teams/{team_id}"` — a router serving GET and POST on `/x` needs `"GET /x"` **and** `"POST /x"` |
| `build_manifest` / `manifest_delta` | methods **comma-joined**, sorted | `"GET,POST /x"` |

An `overrides` entry matching nothing is inert, not an error — over-declaring is safe, mis-spelling is silent.

**Prove you disturbed nothing — the `manifest_delta` gate.** `manifest_delta(stock, composed)` diffs two manifests; the argument order is part of the contract (`stock` first — swapping them inverts every list silently). *Stock* is the tier built **without** your modules, *composed* is what your own factory returns — build both in the test, or the delta comes out empty and proves nothing:

```python
from akgentic.infra import wire_community
from akgentic.infra.server import CommunitySettings, build_manifest, create_app, manifest_delta

from acme_server.app import create_server_app

settings = CommunitySettings()
tier_app = create_app(wire_community(settings), settings)   # stock — the tier as shipped
acme_app = create_server_app(settings)                      # composed — the tier plus your modules

delta = manifest_delta(build_manifest(tier_app), build_manifest(acme_app))
assert delta.routes_removed == [] and delta.middleware_removed == []
assert delta.stock_middleware_reordered is False
assert delta.routes_added == ["GET /acme/reports/{report_id}"]
```

Run it in your own CI: a framework upgrade that reorders the stack then fails your build instead of your users. `stock_middleware_reordered` compares only the *relative* order of stock entries inside the composed list, so slotting your middleware in at any layer never raises it, and a stock middleware that disappeared is reported by `middleware_removed` alone.

**Namespacing conventions** — the builder rejects duplicate module names, duplicate state producers and undeclared route collisions; these keep you from hitting any of them:

- **`name`** — vendor-prefixed kebab-case: `acme-audit`, `contoso-sso`.
- **State keys** — vendor-prefixed snake_case: `acme_audit_sink`. The framework will never introduce a key with a vendor prefix. A module that owns a collaborator can simply hold it as an instance attribute and let the router it builds in `contribute_routes` close over it — no state slot needed at all.
- **Routes** — under a vendor prefix (`/acme/...`) unless deliberately overriding. The framework owns `/readiness`, `/teams`, `/workspace`, `/library`, `/ws`, `/webhook`, `/admin` and `/auth`.
- **Settings** — your own `BaseSettings` with your own `env_prefix`, constructed in your bootstrap and passed to the module's `__init__`. Never add client fields to `ServerSettings`.
- **Services** — the module owns its collaborators. Subclassing `TierServices` is reserved for the case where your routes genuinely want them typed on the services slot; `create_app` accepts any `TierServices` subclass.

**Module or channel?** Needs a URL, a header, or a policy decision → an `AppModule`. Only needs to talk to a team → a channel (`ChannelParser` / `ChannelAdapter`, see [Protocols](#protocols)). A channel reaches none of the six verbs and only sees traffic that already passed identity, so it cannot carry an app extension. Most real platform integrations need one of each — a parser for the inbound messages, a module for the signature check that must run first — meeting at a registry a module publishes into state.

#### Rules for every composition

**Three patterns are forbidden** anywhere outside `build_app` — each bypasses the builder's ordering, validation, or single-writer guarantees, and each is a review flag:

1. calling `app.add_middleware(...)`;
2. calling `app.include_router(...)`;
3. writing `app.state` outside builder-applied `contribute_state` entries and the module's own lifespan.

**Reach the platform through `TeamService`, never through a protocol beneath it.** This is the most common mistake in a client-authored module, and unlike the three above it fails silently — the code works, passes review, and degrades in production on the one tenant large enough to notice.

`TierServices` exposes both the service and the protocol implementations it delegates to, so a module wanting a team listing can reach either:

```python
# WRONG — the layer underneath the seam
rows = services.event_store.list_teams(user_id=user.user_id)

# RIGHT — the seam the server is built around
rows, total = services.team_service.list_teams(user_id=user.user_id, page=1, size=50)
```

They are not two spellings of one call. `EventStore.list_teams` is the storage protocol: it returns **every** matching row, in store order, with no bound. `TeamService.list_teams` is the application seam: it returns one page plus the filtered total, sorted `created_at DESC, team_id DESC`, with `size` capped at `MAX_PAGE_SIZE`. A route built on the first loads a caller's entire archive into memory on every request — fine against the fifty teams on a developer's laptop, and a memory incident against a tenant with fifty thousand.

The portability cost is the other half. `TeamService` is tier-agnostic by construction: it delegates to whichever `EventStore`, `WorkerHandle` and `RuntimeCache` the tier wired, so a module written against it composes unchanged on community, department and enterprise. A module written against `EventStore` has bound itself to a protocol whose implementation the tier is free to swap.

`team_service` is typed `TeamService | None` on the container because the container is built before the service is (`TeamService(services, ...)` needs the container). It is always populated by the time any module composes — but **resolve it per request rather than caching it in `__init__`**, and narrow it explicitly rather than with a bare `assert`, which `-O` strips.

The same rule holds for every protocol on the container. `TeamService` is the entry point; `EventStore`, `WorkerHandle`, `RuntimeCache` and `EventStream` are what it delegates to, and a module reaching past it is taking on a contract the framework does not promise to keep stable.

**Migrating safely — the golden-manifest recipe.** `build_manifest(app)` snapshots the route table and the outermost-to-innermost middleware order. Capture it from the **pre-migration** app first, commit it as the test's expected value, then refactor until the manifest of the new composition is identical — sanctioned deltas pinned and documented one by one.

**`build_app` is not a production entry.** It is the globals-free pure builder, for tests and embedded compositions. Production goes through `create_app` (or the tier's `create_server_app`), which hardwires the invariant process globals (logging, catalog prefix policy) before composing. A `build_app(` call in a tier's `server_app.py` is a review flag.

### REST API

| Method   | Path                            | Description                          |
|----------|---------------------------------|--------------------------------------|
| `POST`   | `/teams/`                       | Create a team from a catalog entry   |
| `GET`    | `/teams/`                       | List all teams — accepts `?meta.<key>=<value>` metadata filters |
| `GET`    | `/teams/{team_id}`              | Get team metadata                    |
| `DELETE` | `/teams/{team_id}`              | Stop and delete a team               |
| `PATCH`  | `/teams/{team_id}/metadata`     | Replace a team's business metadata   |
| `POST`   | `/teams/{team_id}/message`      | Send a message to a running team     |
| `POST`   | `/teams/{team_id}/human-input`  | Provide human input to an agent      |
| `POST`   | `/teams/{team_id}/stop`         | Stop a team (preserve data)          |
| `POST`   | `/teams/{team_id}/restore`      | Restore a stopped team               |
| `GET`    | `/teams/{team_id}/events`       | Get persisted events                 |
| `GET`    | `/workspace/{team_id}/tree`     | List workspace files                 |
| `GET`    | `/workspace/{team_id}/file`     | Read a workspace file                |
| `POST`   | `/workspace/{team_id}/file`     | Upload a file to workspace           |
| `GET`    | `/library/skills`               | List the user's skills and the shared ones, without their content |
| `GET`    | `/library/memories`             | List the user's memories, those an agent deleted included |
| `POST`   | `/library/skills`               | Create a skill, shared if an administrator asks for it |
| `POST`   | `/library/memories`             | Create a memory                      |
| `GET`    | `/library/skills/export`        | Download the user's skills and the shared ones as a JSON file |
| `POST`   | `/library/skills/import`        | Create the skills of such a file, at most 5 MB; `?shared=true` for an administrator |
| `PUT`    | `/library/skills/{record_id}`   | Update a skill                       |
| `PUT`    | `/library/memories/{record_id}` | Update a memory                      |
| `GET`    | `/library/{kind}/{record_id}`   | Get a full record; `kind` is `skills` or `memories` |
| `DELETE` | `/library/{kind}/{record_id}`   | Delete a record for good             |
| `GET`    | `/library/{kind}/{record_id}/versions` | List the earlier versions     |
| `POST`   | `/library/{kind}/{record_id}/restore`  | Restore a version             |
| `WS`     | `/ws/{team_id}`                 | Real-time event stream               |
| `POST`   | `/webhook/{channel}`            | Inbound channel webhook              |

The `/library` routes exist only when a library store is registered (`AKGENTIC_LIBRARY_ENABLED`).

Catalog endpoints are mounted under `/catalog/` and provided by `akgentic-catalog`.

### Team metadata

A team can carry **business metadata** — a small typed document (`{"tenant": "acme", "case_ref": "C-1234"}`) that the deployment defines, the server validates, and callers filter teams by. Three surfaces cover it: `POST /teams` sets it at creation, `GET /teams?meta.<key>=<value>` filters on it, and `PATCH /teams/{team_id}/metadata` replaces it.

Two rules govern all three, and neither is guessable from the endpoint shapes:

- **Metadata is plain JSON, and the client never names its type.** The server resolves the validating type itself, from the team's `catalog_namespace` → `TeamCard.metadata_type`. A `__model__` key anywhere in a metadata body is a **422** — not a hint the server follows, and not silently dropped. This is deliberately unlike `SendMessageRequest.message` / `EmitMessageRequest.message`, which *are* `__model__`-tagged wire envelopes.
- **Metadata filters are equality-only and AND-combined.** No ranges, no prefix or substring matching, no sort-by-metadata. Multiple `meta.` parameters only ever narrow the result set.

Responses carry the metadata as plain JSON too, with the `__model__` tag stripped — so a document read from a response can be sent straight back on a create or an update.

**Create a team with metadata.**

```http
POST /teams
Content-Type: application/json

{
  "catalog_namespace": "acme-support",
  "metadata": {"tenant": "acme", "case_ref": "C-1234"}
}
```

```http
201 Created

{
  "team_id": "6f1e8c4a-...",
  "name": "acme-support",
  "status": "running",
  "user_id": "anonymous",
  "created_at": "2026-08-11T09:00:00Z",
  "updated_at": "2026-08-11T09:00:00Z",
  "metadata": {"tenant": "acme", "case_ref": "C-1234"}
}
```

`metadata` is optional; omitting it, or sending `null` or `{}`, creates a team carrying none. Validation runs *before* the team is placed, so a rejected body creates nothing. Every route returning a team — `POST /teams`, `GET /teams`, `GET /teams/{team_id}`, `POST /teams/{team_id}/restore` — carries the same `metadata` field.

The three rejections, each a `422` with the message in `detail`:

| Condition | `detail` |
|---|---|
| Body carries `__model__` at any depth | `metadata must not contain a '__model__' key at any depth: the metadata type is chosen by the team's catalog entry, never by the request body` |
| **Non-empty** metadata sent to a team whose card declares no `metadata_type` | `this team declares no metadata contract, so metadata cannot be supplied` |
| Body fails the declared schema | `metadata field '<field>' is invalid: <reason>` |

**`POST /teams` failure modes.** The three ways a `catalog_namespace` can fail to yield a team are reported as three different answers, because they call for three different repairs:

| Condition | Status | Body |
|---|---|---|
| The namespace holds nothing — it does not exist | `404` | `detail`: `Catalog namespace not found` |
| The namespace exists but holds no `kind="team"` entry | `404` | `detail`: `Catalog namespace 'x' has no team entry` |
| The namespace exists and its stored entries fail validation | `409` | `detail` + `errors`, carrying the catalog's own message — e.g. `ref marker to 'id_team_prompt' carries key 'params' — a ref marker is a pure pointer and takes no other keys.` |
| The request body itself is rejected (the three metadata rules above) | `422` | `detail`: the reason |

The `409` is deliberately the same status **and the same body** as `GET /admin/catalog/team/{namespace}/resolve` returns for that namespace: both surfaces report one catalog state, and an operator diagnosing a failed create reaches for `/resolve` next.

> **Operator note.** A `409` here means the **stored catalog** is invalid — not your request. Run `GET /admin/catalog/team/{namespace}/resolve` for the same diagnosis, and re-import the namespace to repair it.

**Team-lifecycle failure modes.** The per-team routes distinguish a team that is missing from one that exists in a state forbidding the operation:

| Condition | Status | Body |
|---|---|---|
| Unknown team, or a team the caller may not see | `404` | `detail`: `Team not found`, or `Team <id> not found` on the routes that echo the service's message (404-over-403, no existence leak) |
| The team exists but its state forbids the operation — restoring a running team, stopping a stopped one | `409` | `detail`: the condition, e.g. `Team <id> is already running` |
| Messaging a stopped team | `204` | the team is revived, then the message is delivered (ADR-046) |
| The team has been deleted | `404` | `detail`: the message naming the deletion |

`DELETE /teams/{team_id}` stops a running team before deleting it, so a running team deletes cleanly (`204`) rather than conflicting.

**Filter teams by metadata.** Repeated `?meta.<key>=<value>` parameters add equality filters, AND-combined across distinct keys, on top of the existing `status` and pagination parameters:

```http
GET /teams?meta.tenant=acme
GET /teams?meta.tenant=acme&meta.case_ref=C-1234
GET /teams?meta.tenant=acme&status=running&page=1&size=250
```

```http
200 OK

{
  "teams": [
    {
      "team_id": "6f1e8c4a-...",
      "name": "acme-support",
      "status": "running",
      "user_id": "anonymous",
      "created_at": "2026-08-11T09:00:00Z",
      "updated_at": "2026-08-11T09:00:00Z",
      "metadata": {"tenant": "acme", "case_ref": "C-1234"}
    }
  ],
  "total_count": 1
}
```

`total_count` is the **filtered** total — the number of the caller's teams matching every filter given, not their unfiltered team count — and it stays consistent across page boundaries. Owner scoping is server-side and no filter weakens it: a `meta.` parameter can only narrow the caller's own teams, and another user's team is neither returned nor counted.

A filter narrows the *result set*, not the per-page cost: the store returns every matching row and the page is sorted and sliced in the server, so a request still costs in proportion to the number of matching teams rather than to `size`.

Values travel verbatim; the server escapes the index separator, so a value containing `|` needs nothing from the client. Filtering on a key the metadata model does not mark as indexed is not an error — it simply matches nothing. Two `422`s guard the parameter itself: `?meta.=x` (`query parameter 'meta.' names no metadata key`) and the same key given twice (`query parameter 'meta.tenant' is repeated; metadata filtering is equality-only, so one key cannot carry two values`).

**Replace a team's metadata.** `PATCH` takes a `metadata` envelope and **replaces the stored document outright — it does not merge**. The caller sends a complete document; a field omitted from it is gone, both from the stored value and from the `meta.` filter index. An empty object is validated as `{}` against the declared type: it resets every field to its default, and is a `422` when a field is required. For a team whose card declares no `metadata_type`, `{}` is the only legal body and stores `null`.

```http
PATCH /teams/6f1e8c4a-.../metadata
Content-Type: application/json

{"metadata": {"tenant": "contoso", "case_ref": "C-9999"}}
```

```http
200 OK

{"metadata": {"tenant": "contoso", "case_ref": "C-9999"}}
```

The response body carries what was persisted. The same three `422`s apply. A team that does not exist and a team belonging to another user are both `404` (`Team not found`) — `require_team_access` answers 404-over-403 so the API leaks no team-existence signal. Note the envelope: `PATCH` wraps the document under a required `metadata` key (a bare `{"tenant": "contoso"}` body is a `422`), whereas `TeamResponse.metadata` carries the document directly.

The write is database-first, then a best-effort push to the live team; a `200` means the system of record was updated, so a subsequent `GET /teams?meta.<key>=<new-value>` finds the team.

### Team metadata on the worker surface

Everything above is the **server** API. In the department and enterprise tiers the server does not own the running team — a worker does — so the server forwards team *operations* to the worker that holds it. This section is that internal hop. **If you are writing an application client, you want the server routes above; this surface is for the tiers' `WorkerHandle` adapters.** Workers are never publicly routed (see *Server ↔ Worker Auth* in the architecture docs). In the community tier there is no hop at all: `LocalWorkerHandle` calls `TeamManager` in-process, so nothing here is on the path.

The worker's team routes (`worker/routes/teams.py`):

| Method   | Path                                                   | Returns                                   |
|----------|--------------------------------------------------------|-------------------------------------------|
| `POST`   | `/teams`                                               | `201` `TeamResponse`                      |
| `POST`   | `/teams/{team_id}/message`                             | `204`                                     |
| `POST`   | `/teams/{team_id}/message/{agent_name}`                | `204`                                     |
| `POST`   | `/teams/{team_id}/message/from/{sender}/to/{recipient}`| `204`                                     |
| `POST`   | `/teams/{team_id}/notification`                        | `204`                                     |
| `POST`   | `/teams/{team_id}/human-input`                         | `204`                                     |
| `POST`   | `/teams/{team_id}/stop`                                | `204`                                     |
| `DELETE` | `/teams/{team_id}`                                     | `204`                                     |
| `PATCH`  | `/teams/{team_id}/metadata`                            | `200` **the persisted `Process`**         |
| `POST`   | `/teams/{team_id}/resume`                              | `200` `TeamResponse`                      |

**Verbs on the live actor go to the worker. Reads of persisted state do not.**

That is the rule, and it is what the table above is shaped by. Stopping, resuming, messaging, routing human input and replacing metadata are real work only the owning worker can do — it holds the live orchestrator. A read is a lookup, and the event store already answers it, so all three tiers read `EventStore.load_team()` directly.

The worked example: the worker **used to** expose a `GET /teams/{team_id}`. No tier ever called it, and it was deleted. Two reasons it could not be used, and both generalize to any read route proposed here — it returned a `TeamResponse`, which carries none of the `Process` projection's structural fields (`entry_point`, `supervisors`, `agent_cards`, `message_types`), so it could not satisfy `WorkerHandle.get_team(...) -> Process | None`, which needs them for resume; and routing a read through a worker lets a momentarily-unreachable worker turn a transient network fault into a spurious `404` for a team that plainly exists. Adding a read route back "for symmetry" reintroduces both.

**The worker revalidates metadata. It does not trust the server's word.**

Both metadata-carrying worker routes run the *same* validation the server just ran. This is not belt-and-braces, and the reason is reachability rather than redundancy: **a worker is reachable by anything holding its address.** The server-side check protects the server's callers and says nothing about who else can reach this route. "The server already checked" is a *deployment assumption* — workers are internal-only — and a deployment assumption is not a security property; it holds until a network policy changes.

It costs nothing to hold: the worker already knows `metadata_type` without a catalog lookup — off the create body's `team_card` on the way in, off the persisted `Process` thereafter. And it is the **same shared helper** (`server/services/_metadata_payload.py`), called from both surfaces — not a second copy. Do not "deduplicate" one call site away: two validators drift, and this one is a security control.

**Create.** `WorkerCreateTeamRequest` carries `metadata` as a top-level field of plain JSON, exactly as the server's `CreateTeamRequest` does:

```http
POST /teams
Content-Type: application/json

{
  "team_card": {"...": "pre-resolved by the server"},
  "user_id": "u-42",
  "user_email": "ops@contoso.example",
  "metadata": {"tenant": "acme", "case_ref": "C-1234"}
}
```

The `201` body is a `TeamResponse` whose `metadata` is plain JSON with the `__model__` tag stripped. Validation runs **before** anything is created, so a rejected body creates nothing — no team, no cached handle.

**Replace metadata.** `PATCH` takes the same `{"metadata": {...}}` envelope as the server's, validated against the `metadata_type` the **persisted** `Process` declares (never a fresh catalog lookup — the type cannot change for a live team, and re-resolving would let a catalog edit silently change what an existing team accepts). It replaces outright and does not merge.

```http
PATCH /teams/6f1e8c4a-.../metadata
Content-Type: application/json

{"metadata": {"tenant": "contoso", "case_ref": "C-9999"}}
```

```http
200 OK

{
  "__model__": "akgentic.team.models.Process",
  "team_id": "6f1e8c4a-...",
  "team_name": "case-triage",
  "entry_point": {"...": "the projected entry-point ref"},
  "supervisors": ["...the projected first-layer refs"],
  "agent_cards": ["...one ref per reachable role"],
  "status": "running",
  "user_id": "u-42",
  "metadata": {"__model__": "acme.models.CaseMetadata",
               "tenant": "contoso", "case_ref": "C-9999"},
  "metadata_indexes": ["tenant|contoso", "case_ref|C-9999"]
}
```

**Read the stored value off that response; do not echo what you sent.** The write path re-derives `metadata_indexes` from the new document, and this response is the *only* place that re-derivation becomes observable to the caller. A caller that echoes its own request body reports an index that may not exist.

Note what the response is **not**: not a `TeamResponse` (which carries neither the projection's structural fields nor `metadata_indexes`) and not the server's `TeamMetadataResponse`. It is the full persisted `Process`, and its `__model__` tags are **left intact** — the one place in this surface where they are. That is deliberate and structural: this is a worker→server internal hop, not a client response, and the tag is precisely what lets a tier adapter reconstruct a typed `Process` — including a `metadata` value of the team's concrete declared class — to satisfy `WorkerHandle.update_team_metadata(...) -> Process`. Strip it for consistency and the caller has nothing to reconstruct from.

A **failed** best-effort push to the live orchestrator still returns `200`. The database is the system of record and the actor re-reads on its next resume, so reporting an error would misdescribe a write that stands.

**`__model__`, in both directions.** Metadata is plain JSON on the wire here exactly as on the server surface: a `__model__` key at any depth in a request body is a **422**, and outbound values are stripped, so a document read from a worker response can be sent straight back. The scan runs **first and unconditionally** — so a tagged body sent to a team whose card declares no `metadata_type` is answered with the `__model__` reason, not the misleading "this team takes no metadata". The `PATCH` **response** above is the single exception, for the reason given there.

The rejections are the server's three `422`s, verbatim, on both worker routes:

| Condition | `detail` |
|---|---|
| Body carries `__model__` at any depth | `metadata must not contain a '__model__' key at any depth: the metadata type is chosen by the team's catalog entry, never by the request body` |
| **Non-empty** metadata sent to a team whose card declares no `metadata_type` | `this team declares no metadata contract, so metadata cannot be supplied` |
| Body fails the declared schema | `metadata field '<field>' is invalid: <reason>` |

An **absent or empty document is validated as `{}`** when the card declares a `metadata_type`: the type's defaults land, and a required field is enforced with the same `422` as a body that leaves it out. A card that declares no `metadata_type` accepts only an absent or empty document, and stores `null`.

`PATCH` answers `404` for an unknown or deleted `team_id`. Lifecycle failures map through the module's shared error mapper (`404` for not-found/deleted, `409` otherwise); the validation `422`s deliberately bypass it, since its string match would report a validation failure as a conflict.

### Authentication contract & enforcement

Authentication is **one tier-agnostic contract** that `akgentic-infra` owns, plus a shared enforcement mechanism the tiers compose. Per ADR-034 (`_bmad-output/akgentic-infra/decisions/adr-034-tier-agnostic-auth-contract.md` — its current-vs-Design-D diagrams show the before/after assembly, the one-contract/one-mechanism target, the twice-vs-once request flow, and the ownership table), a tier no longer hand-wires its own copy of the auth assembly; it implements the resolver and composes the building block.

**The contract — `AuthStrategy` (`protocols/auth.py`).** A `@runtime_checkable` Protocol with one async resolver:

```python
async def resolve_request_user(self, connection: HTTPConnection) -> RequestUser: ...  # raises HTTPException(401)
def get_auth_routes(self) -> list[BaseRoute]: ...                                      # community returns []
```

The boundary speaks the **neutral infra `RequestUser`** (`{user_id, email, roles}`, `server/auth.py`); a tier's richer identity type (e.g. an `AuthenticatedUser` carrying `name`/`auth_method`) is projected to `RequestUser` **inside** the resolver, not at a separate per-tier seam. The contract is **async-native** — there is no synchronous entry point (removed in Story 40.1). A tier that fails to implement the resolver fails `isinstance(..., AuthStrategy)` and the shared contract test, so the half-wiring that produced the enterprise `/admin/catalog/*` 401 becomes structurally impossible to ship silently.

**The shared `RequireAuth` building block (`server/middleware/require_auth.py`).** One ASGI middleware (`RequireAuthMiddleware`) that, per non-`OPTIONS` / non-allowlisted `http`/`websocket` scope:

1. awaits `services.auth.resolve_request_user(connection)` **exactly once**,
2. stashes the resolved `RequestUser` on `request.state.request_user` (the same stash the gate, the caller-identity scope, and the mutation-log audit all read), and
3. on a raising resolver, rejects **pre-routing** — WebSocket close `1008`, else a `JSONResponse` 401.

It is parameterized by the allowlists the tier supplies: `exact_allowlist` (default `frozenset({"/readiness"})`) and `prefix_allowlist` (default `("/auth/",)`).

**Override seam (bounded extensibility).** The block is pluggable at the edges only:

- `requires_principal(connection) -> bool` — a tier predicate (richer than the static allowlists) that exempts paths authenticated by a *different* mechanism (e.g. an HMAC-verified signed-webhook or Dapr fan-out path) without treating them as anonymous.
- `on_reject(connection, exc) -> Response` — the tier shapes its own HTTP 401 (JSON vs redirect-to-login, `WWW-Authenticate` header, etc.). The WebSocket `1008` close is fixed.
- **Guarded escape hatch** — a tier MAY supply a wholly custom middleware **only if** it passes the shared stash-contract test (resolve once → stash `request.state.request_user` → 401-on-raise pre-routing).

The load-bearing invariant — **resolve-once + stash key + 401-on-raise pre-routing** — is **never** overridable; only the edges are.

**The seam reads the stash; the gate is unchanged.** `get_request_user` (`server/auth.py`) returns the stashed `RequestUser` when the middleware populated it, else the community anonymous default (`RequestUser(user_id="anonymous")` — never `None`, never raises). Auth therefore runs **once per request**, not twice. The catalog gate `require_authenticated_principal` keeps `Depends(get_request_user)` and **still never 401s on its own** — the strategy raises 401, the shared middleware is the pre-routing 401 path.

**`require_team_access` — resource-ownership authorization (`server/routes/_team_access.py`).** A per-route `Depends` (authorization, *not* authentication — middleware has no route/param knowledge) that resolves the team `Process` by `team_id` via the team-access seam (`get_team_service` → `TeamService.get_team`) and allows iff `process.user_id == principal.user_id` **OR** `"admin" in principal.roles`; otherwise it raises **404** (404-over-403 — no existence leak). It is mounted on the per-`team_id` routes (`GET`/`DELETE /teams/{id}`, `POST /teams/{id}/message`, `GET /teams/{id}/events`) and mirrors ADR-028's `require_namespace_owner_or_admin`. The check and the team-access seam are **infra-owned**; the RBAC role *vocabulary* and enterprise's tenant intersection stay tier-side.

**Per-tier wiring (infra-owned vs tier-owned).**

| Tier | Resolver | Middleware |
|---|---|---|
| Community (`NoAuth`) | trivial anonymous — returns `RequestUser(user_id="anonymous")`, never raises; `get_auth_routes` → `[]` | mounts **none** (nothing to enforce) — behaviour byte-unchanged |
| Department | implements `resolve_request_user` (its credential dispatch, projecting to `RequestUser`) | composes the shared `RequireAuth` block into its own stack with its own allowlists |
| Enterprise | implements `resolve_request_user` (its credential dispatch + tenant scoping) | composes the shared `RequireAuth` block into its own stack with its own allowlists |

**Infra owns** the `AuthStrategy` contract, the `RequireAuth` building block, the stash + `get_request_user` seam, and `require_team_access`. **Tiers own** their credential dispatch (which sources, in what priority), their middleware-stack composition / layer ordering, their allowlist *contents*, and their RBAC role vocabulary. Department / enterprise document only their own composition and allowlists; they point here for the contract.

**Running with real authentication (licensed).** The community tier ships anonymous (`auth_strategy="noauth"`, the default). To run it with real auth, install `akgentic-infra-auth` — a **separately-licensed, non-open-source** plugin — into the same environment as `akgentic-infra` from a private index, direct URL, or vendored wheel (**not** public PyPI, and **not** an `akgentic-infra[auth]` extra — infra's public metadata never names the private package). The plugin registers a **zero-argument factory** under the `akgentic.infra.auth.strategies` entry-point group; the operator then sets `auth_strategy="oidc"` (the plugin's registered name). The factory reads its **own** configuration (OIDC issuer, client id/secret, backing-store connection strings) — infra passes it **no arguments**, and `CommunitySettings` carries only the selector string, never auth-provider fields. Resolution is **fail-closed**: until the plugin registers its entry point, any non-`"noauth"` selector fails loud at wire time (`UnknownAuthStrategyError`, empty discoverable list) — never a silent anonymous fallback. So the community + real-auth path is present but becomes *operational* only once the licensed plugin registers that entry point (a separate `akgentic-infra-auth` follow-up). See ADR-037.

**Namespace proximity — `akgentic.infra.auth` is the plugin's, not infra's.** The plugin's `akgentic.infra.auth` namespace merges into infra's shared `akgentic.infra.*` namespace via `pkgutil.extend_path`, so it sits **beside** the infra-owned `akgentic.infra.server.auth` and `akgentic.infra.protocols.auth` — but it is **not** infra-owned. Infra does not depend on, import, or ship the plugin; the entry-point group is the only seam between them.

### Interaction channels

An external channel (Telegram today) reaches a team through one route and leaves it through one subscriber:

```
inbound   POST /webhook/{channel} → ChannelParser.parse → ChannelMessage
          → ChannelRouter.route(message, ChannelRouteContext) → TeamService
outbound  SentMessage → ChannelDispatcher → find_binding_sync(team_id, agent_name)
          → ChannelAdapter.deliver(msg, binding)
```

A channel is configured in `settings.channels` as a `ChannelConfig`: `parser_fqcn`, `adapter_fqcn`, an optional `router_fqcn`, and one `config` dict passed to all three constructors (so each must tolerate keys meant for the others).

**The route parses and routes, nothing else.** What a message *does* is the router's decision. A channel that names no router gets `DefaultChannelRouter`:

1. `/new [text]` releases the binding and starts a fresh team; `/unregister` releases it; `/status` reports the bound team and its state. `/register <team-id> @Agent` binds the chat to a team the message names — see below. Any other command reaches the team as ordinary text.
2. A bound conversation's message is sent **as the bound agent** — the binding says which agent this chat is — to the `@Name` the message **starts** with, else the first one in the message it replies to, else the team's default recipient. A name anywhere else is part of the sentence: `@Expert_1, ask a joke to @Support_0` goes to the Expert, and naming the Support is the Expert's instruction. The text is passed verbatim. A stopped bound team is revived by the send itself, through `TeamService`, silently — the router reads no status and performs no resume of its own (ADR-046); a bound team the service no longer knows, or has deleted, is reported to the chat with a `/new` remedy and nothing is sent.
3. An unbound conversation's message starts a team from `message.catalog_entry` (else the parser's `default_catalog_entry`), binds the conversation to it, and announces it: *"Started a new session — team `<id>` as `<agent>`."* `/new` announces the same way, through the same helper. That notice is the only place a chat learns those two names, and `/register` reads them back out of a reply.

Subclass it and override one hook (`on_command`, `on_bound`, `on_unbound`) to change one rule.

**The binding is the authorization, by construction.** The webhook is unauthenticated, so every payload field is untrusted. `ChannelRouteContext` holds the registry and `TeamService` privately and exposes only methods scoped to *this* conversation — `find_binding`, `release`, `initiate_team`, `send`, `send_to`, `bound_process`, `bind_team`, `notify`. None of them addresses a team by id, so a router acting through the context cannot reach another chat's team. Review still checks that a router does not reach *past* the context — into its private attributes or `app.state` — for a service that takes a team id.

**`ChannelMessage.team_id` is a creation key, never an address.** It is read only when the conversation is unbound, and passed to `PlacementStrategy.create_team`, whose contract every tier implements:

| The key… | Outcome |
|---|---|
| is unknown | the team is created under that id |
| is being created right now for the **same** user | the call waits and gets the same team (or the same failure) |
| is being created for **another** user, or names a team that **exists** | `PlacementError` 409 `team_id_conflict` |

So a key can start a team but never reach one. `None` (Telegram's parser sets none) means a fresh id and no collapsing. Community enforces this in `LocalPlacement` with an in-process future per key; a multi-replica tier needs an atomic claim in a shared store.

**`/register` is off by default, and is the one hole in the rule above.** It binds a chat to the team and agent the message names, through the context's single team-id-taking method, `bind_team`. Enable it per channel, only where chat users are trusted:

```python
ChannelConfig(
    parser_fqcn="akgentic.infra.adapters.shared.telegram_parser.TelegramChannelParser",
    adapter_fqcn="akgentic.infra.adapters.shared.telegram_adapter.TelegramChannelAdapter",
    config={"token": "…", "allow_register": "true"},
)
```

`/register <team-id> @Agent`, or a `/register` **replying** to a message that names what the command leaves out. Each name falls back on its own — the command's words first, then the quotation — because the two routinely arrive from different places: a notice names the team and no agent, so replying to it with `/register @HumanProxy_0` supplies the missing half by hand. Both names are required: there is no entry-point default, because learning the entry point's name would mean looking the team up.

**Neither name is verified, deliberately.** A lookup would make the command an existence oracle — a chat could ask "is this id live?" and read the answer off the reply — while checking nothing that matters, since the payload carries no identity to compare against `Process.user_id`. A binding naming a team that does not exist is inert: the next message finds no team, and the outbound path never matches it. The cost of a mistyped id is the user's own conversation. It also means `bind_team` touches the registry only, never the team service, and an agent deeper than the first layer (`@Expert_1`) binds fine — `Process` could never have confirmed it anyway.

**Metadata has two destinations.** `team_metadata` goes to team creation and is validated against the card's declared contract. `binding_metadata` is stored verbatim on the `ChannelBinding` for the router's own later use — unvalidated, from an unauthenticated payload, never proof of identity.

**Who speaks, and to whom.** `ChannelRouteContext.send(content)` sends as the bound agent to the team's first supervisor that is not itself; `send_to(recipient, content)` sends as the bound agent to a named one. Both go through `TeamService.send_message_from_to`, which takes a proxy for the *sender* and calls `send()` on it, so the team sees one of its own members speaking rather than an anonymous injection. The recipient is the first supervisor that is not the sender, else the entry point. There is **no** fallback to the team's default entry: that path stamps the entry point as the sender, so a chat bound to any other member would speak with someone else's voice. A team holding nobody else raises `NoDefaultRecipientError`, and the router asks the user to name an agent instead.

**Order and blanks.** `initiate_team` creates, **binds**, then sends — the team may answer at once, and outbound delivery only finds the chat once the binding exists. A blank or whitespace-only message is never sent to a team; a blank first message still creates and binds it. It returns the team's `Process`, whose `entry_point.name` is the agent the binding was written for. Only the entry point is bound: another user-proxy member is a different human.

**Threads.** Every `TeamService` call from the router runs via `asyncio.to_thread` (creation spawns actors). Registry calls stay on the event loop: `YamlChannelRegistry`'s read-modify-write is safe only because the loop serialises it.

**Errors.** An unparseable update is acknowledged (204) and dropped — a channel redelivers anything non-2xx forever. Everything the router raises propagates and is mapped exactly as on `POST /teams`.

### Frontend Adapter Plugin (removed)

The V1 frontend-adapter plugin system was removed — the Angular frontend consumes the native V2 API directly; see the modular app assembly decision record (`_bmad-output/akgentic-infra/decisions/adr-039-modular-app-assembly-appmodule-contract.md`).

### Shared Adapters

Tier-agnostic adapters that work across community, department, and enterprise deployments:

| Adapter                      | Description                                                  |
|------------------------------|--------------------------------------------------------------|
| `ChannelDispatcher` | Per-team outbound message dispatcher — routes `SentMessage` events to registered channel adapters |
| `TelegramChannelAdapter`     | Delivers outbound messages via the Telegram Bot API          |
| `TelegramChannelParser`      | Parses inbound Telegram webhook payloads                     |
| `ChannelParserRegistry`      | Resolves and holds each channel's parser, adapter and router from config |
| `DefaultChannelRouter`       | The routing rules a channel gets when it names no `router_fqcn` |
| `ChannelRouteContext`        | One webhook request's view of the channel services, scoped to one conversation |
| `EventStreamSubscriber`      | Event subscriber that routes orchestrator events to the team's `EventStream` |
| `RuntimeCacheEvictionSubscriber` | Event subscriber that evicts a stopped team's handle from the worker's `RuntimeCache` |
| `TelemetrySubscriber`        | Event subscriber that traces messages via Logfire            |

### Typed `app.state` access (`StateKey[T]`)

The composed app carries the wired services on FastAPI's `app.state` so routes can reach them. `app.state` is a `starlette.datastructures.State` whose attribute reads are typed `Any`, so routes used to `cast(...)` every read. `StateKey[T]` (see ADR-030 — Typed `app.state` Access via a `StateKey[T]` Registry) replaces that with a typed, serialization-free handle to one slot. The API is three calls:

- `KEY.set(source, value)` — the producer writes the slot.
- `KEY.get(source) -> T | None` — soft read; returns the key's `default` when the slot is unset (or raises `LookupError` if the key is `required=True`).
- `KEY.require(source) -> T` — loud read; never returns `None` (raises `LookupError` when unset/`None`).

`source` may be a `FastAPI`, `Request`, or `WebSocket`. A key is declared once as a module-level constant — that declaration *is* the registration; there is no central registry. `StateKey("name", *, default=..., required=...)` is the full constructor.

**Producer / consumer.** The community slots are produced by `CoreModule.contribute_state()` (`server/modules/core.py`) as builder-applied `StateEntry` contributions, and routes (the consumers) read the same key handle:

```python
# producer — server/modules/core.py (CoreModule.contribute_state)
SERVICES.entry(self._services)
TEAM_SERVICE.entry(self.team_service)

# consumer — server/routes/teams.py
team_service = TEAM_SERVICE.require(request)
```

**Soft defaults.** A key declared with a `default` reads that default back when its slot was never set: `CHANNEL_PARSERS` defaults to `None`, `DRAINING` defaults to `False`. So `CHANNEL_PARSERS.get(request)` returns `ChannelParserRegistry | None` without any `getattr(..., None)` at the call site.

**`Depends` bridge.** DI-shaped handlers wrap the same key in a one-line provider — no second source of truth:

```python
def get_team_service(request: Request) -> TeamService:
    return TEAM_SERVICE.require(request)
```

**Key lives with its producer.** Server keys are declared in `server/state_keys.py`, worker keys in `worker/state_keys.py` — each in the package that writes the slot. Both tiers export a `SERVICES` key, but they are different keys typed to different containers (`TierServices` server-side, `WorkerServices` worker-side); the worker route imports its own (`from akgentic.infra.worker.state_keys import SERVICES`). Department and enterprise tiers adopt these keys on their own branches/PRs — a tracked follow-up (see `_bmad-output/akgentic-infra-department/migration-plan-lift-shared-auth-and-http-helpers-to-akgentic-infra.md`); the coexistence with the older `cast`/`getattr` style during that rollout is intentional.

## CLI

The `ak-infra` command provides a terminal interface to the server.

### Team management

```bash
ak-infra team list                      # List all teams
ak-infra team get <team_id>             # Show team detail
ak-infra team create <catalog_entry>    # Create a team
ak-infra team delete <team_id>          # Delete a team
ak-infra team restore <team_id>         # Restore a stopped team
ak-infra team events <team_id>          # Show team events
```

### Messaging

```bash
ak-infra message <team_id> <content>                    # Send a message
ak-infra reply <team_id> <content> --message-id <id>    # Reply to agent request
ak-infra chat [TEAM_ID]                                 # Interactive REPL
ak-infra chat --create <catalog_entry>                   # Create + chat
```

### Workspace

```bash
ak-infra workspace tree <team_id>                  # List files
ak-infra workspace read <team_id> <path>            # Read a file
ak-infra workspace upload <team_id> <local_path>    # Upload a file
```

### REPL Commands

Inside `ak-infra chat`, use `/` for slash commands:

| Command             | Description                    |
|---------------------|--------------------------------|
| `/help`             | Show available commands        |
| `/status`           | Show team status               |
| `/agents`           | List team agents               |
| `/history [N]`      | Show recent messages           |
| `/files`            | Show workspace files           |
| `/read <path>`      | Read a workspace file          |
| `/upload <path>`    | Upload a file                  |
| `/stop`             | Stop the team                  |
| `/restore`          | Restore a stopped team         |
| `/switch <team_id>` | Switch to another team         |

### Global Options

```bash
ak-infra --server http://localhost:8000   # Server URL (default)
ak-infra --api-key <key>                  # Credential for auth (see below)
ak-infra --format table|json              # Output format
```

`--api-key` accepts either credential type and routes it to the correct
header automatically: a structured API key (the `ak_<id>_<secret>` form
issued by `api-key bootstrap` / `POST /auth/apikeys`) is sent as
`X-API-Key`, while any other value is treated as a pre-resolved OIDC
bearer token and sent as `Authorization: Bearer`.

## Configuration

All settings are loaded from environment variables prefixed with `AKGENTIC_`.

### Server Settings (all tiers)

| Variable                       | Default       | Description                      |
|--------------------------------|---------------|----------------------------------|
| `AKGENTIC_HOST`                | `127.0.0.1`  | Bind address. The default answers this machine only — see [Reaching the server from elsewhere](#reaching-the-server-from-elsewhere) |
| `AKGENTIC_PORT`                | `8000`        | Port number                      |
| `AKGENTIC_LOG_LEVEL`           | `INFO`        | Log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`). Invalid values fall back to `INFO`. |
| `AKGENTIC_CORS_ORIGINS`        | `["http://localhost:4200"]` | Allowed CORS origins (JSON list). `[]` disables the middleware |
| `AKGENTIC_ALLOWED_HOSTS`       | `[]`; community: `["localhost", "127.0.0.1"]` | Host names the server answers to, without a port (JSON list). Any other `Host` header gets a 400, WebSockets included. `[]` disables the check |
| `AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES` | `[]` | Module prefixes, or full class paths, that a catalog entry, a message or a team card may name, on top of the framework packages. Comma-separated or JSON list. Startup-only, same value on every worker — see [Classes from outside the framework](#classes-from-outside-the-framework) below. |
| `AKGENTIC_DESCRIPTION_PROVIDER` | `openai` (`DEFAULT_LLM_PROVIDER`) | Provider of the team-description generator (an `akgentic.llm.ModelConfig` provider id). Empty turns the generator off. |
| `AKGENTIC_DESCRIPTION_MODEL`   | `gpt-6-luna` (`DEFAULT_LLM_MODEL`) | Model of the team-description generator. Empty turns the generator off. |
| `AKGENTIC_TEAM_DELETE_MODE`    | `hard`        | What deleting a team does to its **record** (`Process`, events, agent states): `hard` purges it, `soft` retires it with status `DELETED`. The workspace trees are the other half — `AKGENTIC_WORKSPACE_DELETE_MODE`. Workers read the same variable. A retired team answers 404 like a purged one. |
| `AKGENTIC_WORKSPACE_DELETE_MODE` | `hard`      | What deleting a team does to its **workspace trees**: `hard` removes the team's own tree, `soft` keeps every tree on disk. Independent of `AKGENTIC_TEAM_DELETE_MODE` by design: soft record + hard workspace keeps a recoverable record whose files are gone; hard record + soft workspace leaves trees on disk with no record pointing at them, and nothing reclaims them later. |
| `AKGENTIC_LIBRARY_ENABLED`     | `true`        | Whether agents may use the library of memories and skills, and whether the `/library` routes exist. Workers read the same variable. |

#### Reaching the server from elsewhere

The community server has no login by default, and its agents can run tools, so it
answers this machine only. To serve another machine, or to run in a container with
a published port, set all four:

```bash
AKGENTIC_HOST=0.0.0.0
AKGENTIC_ALLOWED_HOSTS='["agents.acme.example"]'            # the name clients use
AKGENTIC_CORS_ORIGINS='["https://app.acme.example"]'        # the frontend's origin
AKGENTIC_AUTH_STRATEGY=<a real strategy>                    # needs the auth extra
```

The server logs a warning at startup when it listens beyond this machine without a
login. It reads `AKGENTIC_HOST`, so it cannot see a `uvicorn --host` option.

The host check does not support IPv6 addresses such as `[::1]`: use `localhost`.

### Community Settings (extends server)

| Variable                       | Default        | Description                        |
|--------------------------------|----------------|------------------------------------|
| `AKGENTIC_WORKSPACES_ROOT`     | `workspaces`   | Root directory for team workspace storage |
| `AKGENTIC_EVENT_STORE_PATH`    | `data/event_store` | Root directory for event store persistence |
| `AKGENTIC_CATALOG_PATH`        | `data/catalog` | Catalog directory for team/agent/tool/template definitions |
| `AKGENTIC_LIBRARY_PATH`        | `data/library` | Root directory for memories and skills. Applies to the `yaml` backend only |
| `AKGENTIC_CHANNEL_REGISTRY_PATH` | `None`      | Path to channel registry YAML; disabled when unset. Applies to the `yaml` backend only; ignored on `mongo` and `postgres`, which keep the bindings in the database |
| `AKGENTIC_PERSISTENCE_BACKEND` | `yaml`         | `yaml`, `mongo` or `postgres`. Selects the backend for the team event store, the catalog, the channel bindings and the library; see [Database persistence](#database-persistence-community-tier) |
| `AKGENTIC_POSTGRES_DSN`        | `None`         | `postgresql://user:password@host:port/db`. Required when the backend is `postgres`, ignored otherwise. Held as a secret: it never appears in the settings' `repr` |
| `AKGENTIC_MONGODB_URI`         | `None`         | `mongodb://…` or `mongodb+srv://…`. Required when the backend is `mongo`, ignored otherwise. Held as a secret |
| `AKGENTIC_MONGODB_DATABASE_NAME` | `akgentic`   | MongoDB database for the team events, the catalog (collection `catalog_entries`), the channel bindings (collection `channel_users`) and the library (collections `library_*`) |

The persistence fields carry enterprise's names (`persistence_backend`,
`postgres_dsn`, `mongodb_uri`, `mongodb_database_name`) under this tier's
`AKGENTIC_` prefix.

#### Database persistence (community tier)

By default the community tier keeps team state under `AKGENTIC_EVENT_STORE_PATH`,
the catalog under `AKGENTIC_CATALOG_PATH` and the library of memories and skills
under `AKGENTIC_LIBRARY_PATH`, as YAML files. **If you moved the first two, for
instance to a mounted volume, set the third beside them.** With
`AKGENTIC_PERSISTENCE_BACKEND=mongo` or `postgres` all three move to that database,
and the three path settings are ignored. The channel bindings follow the backend
too, beside the teams they point at:

| Backend    | Team events (`akgentic-team`) | Catalog (`akgentic-catalog`) | Channel bindings | Library (`akgentic-tool`) | Extra |
|------------|-------------------------------|------------------------------|------------------|---------------------------|-------|
| `mongo`    | `MongoEventStore`             | `MongoEntryRepository`       | `MongoChannelRegistry` (collection `channel_users`) | `MongoLibraryStore` | `akgentic-infra[mongo]` |
| `postgres` | `NagraEventStore`             | `PostgresEntryRepository`    | `PostgresChannelRegistry` (table `channel_users`) | `PostgresLibraryStore` | `akgentic-infra[postgres]` |

**MongoDB**

1. Install the extra: `pip install "akgentic-infra[mongo]"`. No setup step is
   needed: the stores create their own indexes.
2. Seed the catalog, e.g.
   `ak-catalog --backend mongo --uri mongodb://localhost:27017 --db akgentic import <bundle.yaml>`.
3. Start the server with:

   ```bash
   AKGENTIC_PERSISTENCE_BACKEND=mongo
   AKGENTIC_MONGODB_URI=mongodb://akgentic:secret@localhost:27017
   AKGENTIC_MONGODB_DATABASE_NAME=akgentic
   ```

**PostgreSQL**

1. Install the extra: `pip install "akgentic-infra[postgres]"`.
2. Create the tables of every package. The password in the variable must be
   percent-encoded, because the driver's errors quote part of a string it misreads:

   ```bash
   export DB_CONN_STRING_PERSISTENCE=postgresql://akgentic:secret@localhost:5432/akgentic
   python -m akgentic.infra.scripts.init_db
   ```

   Run it again after an update: it adds only what is missing. A deployment older
   than the library needs it once. Until then only the library fails, with a
   missing table.

3. Seed the catalog, e.g. `ak-catalog --backend postgres import <bundle.yaml>`.
4. Start the server with:

   ```bash
   AKGENTIC_PERSISTENCE_BACKEND=postgres
   AKGENTIC_POSTGRES_DSN=postgresql://akgentic:secret@localhost:5432/akgentic
   ```

Notes:

- Only the `postgresql://` scheme is accepted. Nagra rejects `postgres://`.
- Selecting a database backend without its extra fails at startup with
  `PersistenceBackendUnavailableError`, naming the missing modules.
- On `mongo` and `postgres` the channel registry lives in the database
  (collection / table `channel_users`) and `AKGENTIC_CHANNEL_REGISTRY_PATH` is
  ignored. Workspaces (`AKGENTIC_WORKSPACES_ROOT`) stay on the filesystem on
  every backend.
- On `postgres` the server creates no table: until the command of step 2 has run,
  every operation fails with an error such as
  `relation "channel_users" does not exist`.
- Switching an existing deployment from `yaml` to a database carries no channel
  bindings over — there is no copy tool, so each chat starts a new team on its
  next message. Teams do not carry over either unless you copy them yourself.
- This does not make the community tier multi-instance: run **one** server per
  database. Each server restores the teams it finds `RUNNING` at boot, so two
  servers on one database would run the same team twice.
- Code that composes its own server can bypass the setting for one store with
  `wire_community(settings, event_store=..., catalog_repository=..., channel_registry=..., library_store=...)`.
  The same call takes `telemetry_subscriber=...`, an `EventSubscriber` instance that
  replaces the stock `TelemetrySubscriber` and nothing else; `create_server_app`
  passes it through.

### Worker Settings (all tiers)

Worker settings use the `AKGENTIC_WORKER_` prefix (`AKGENTIC_WORKER_HOST`, `_PORT`,
`_LOG_LEVEL`, `_SHUTDOWN_DRAIN_TIMEOUT`, `_SHUTDOWN_PRE_DRAIN_DELAY`, `_WORKER_LABELS`).
Two worker settings are the exception and read an **un-prefixed** variable, the same one
the server reads, so the two processes cannot disagree:

| Variable | Default | Description |
|---|---|---|
| `AKGENTIC_TEAM_DELETE_MODE` | `hard` | The record half of a team deletion (`hard` purges, `soft` retires). `AKGENTIC_WORKER_TEAM_DELETE_MODE` is **not** read. The worker has no workspace setting: only the server removes trees. |
| `AKGENTIC_LIBRARY_ENABLED` | `true` | Whether agents may use the library of memories and skills. `AKGENTIC_WORKER_LIBRARY_ENABLED` is **not** read. |

### Document reader (tool-owned variables)

akgentic-tool's `DocumentReader` reads these variables directly. The worker declares
none of them; a deployment configures the reader by exporting them in the process that
runs the teams (the worker, or the single process on the community tier). An empty value
counts as unset, and a value set explicitly on a reader card wins over the variable.

| Variable | Tool default | Effect |
|---|---|---|
| `AKGENTIC_DOCUMENT_READER_PROVIDER` | `openai` | `openai`/`openai-chat` → `OpenAI()`, `azure`/`azure-chat` → `AzureOpenAI()`; anything else logs a WARNING and keeps `openai` |
| `AKGENTIC_DOCUMENT_READER_MODEL` | `gpt-6-luna` | Vision-fallback model; the deployment name on Azure |
| `AKGENTIC_DOCUMENT_READER_DOCINTEL_ENDPOINT` | unset | Azure Document Intelligence for Pass 2: the only path that OCRs scanned PDFs |
| `AKGENTIC_DOCUMENT_READER_DOCINTEL_KEY` | unset | Document Intelligence key, read from the environment when the reader builds Pass 2 and never serialised; unset means `DefaultAzureCredential` (managed identity) |

- **Azure OpenAI** additionally needs `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and
  `OPENAI_API_VERSION` — the same variables the `akgentic.llm` `azure` provider reads.
- **The two Document Intelligence variables** need an akgentic-tool release that includes
  b12consulting/akgentic-tool#435, installed with the `[docs]` extra.

### Utility model defaults

`akgentic.infra.server.settings` defines one pair, `DEFAULT_LLM_PROVIDER = "openai"`
and `DEFAULT_LLM_MODEL = "gpt-6-luna"`, the default of the server's team-description
generator. Override it through `AKGENTIC_DESCRIPTION_PROVIDER` / `_MODEL`.

- **The description generator is on by default.** On every tier that does not opt out,
  each new team makes one LLM call, billed to the deployment's `OPENAI_API_KEY` (or to
  whichever provider the two variables select). Department and Enterprise inherit this
  through `ServerSettings`, so their deployment configuration must set
  `AKGENTIC_DESCRIPTION_PROVIDER` or `AKGENTIC_DESCRIPTION_MODEL` to an empty string to
  turn it off.

### Classes from outside the framework

A catalog entry, a typed message and a team card sent to a worker all name Python
classes by path, and loading one imports its module. A path is accepted only from
the framework packages (`akgentic.core`, `.llm`, `.tool`, `.agent`, `.team`,
`.catalog`), from the classes you register, or from what
`AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES` lists. Anything else is refused before the
import: 400 on the message routes, 422 on the worker's `POST /teams`.

A typed message sent to an agent (`/message*`) must also be of a class the team lists
in `message_types`.

`/notification` publishes into the team's record without an agent reading it, so it
takes only notifications: a `NotificationMessage`, an `EventMessage` carrying a
`ClosedNotification` (the frontend's dismissal), and a message or event class you
register. The team's `message_types` do not count there.

Register your own agent, config, tool, message, metadata and compaction classes before
you create the app, in the server **and** in every worker:

```python
from akgentic.catalog import register_classes

register_classes(AcmeAgent, AcmeAgentConfig, AcmeSearchTool, AcmeMessage)
app = create_server_app()
```

Where none of your code runs, as in the `ak-catalog` CLI, use the variable. An item is a
module prefix, or the full path of one class:

```bash
# comma-separated
AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES=acme.core.agents.,acme.core.models.CaseIngestionConfig

# JSON list — equivalent
AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES=["acme.core.agents.","acme.core.models.CaseIngestionConfig"]
```

The framework packages are always present; the setting only ever widens. A missing
trailing dot is added for you. A malformed value stops the server at startup; a worker
reads the variable on first use, so there it fails the first request that needs it.
Prefer the narrowest prefix that covers your classes (`acme.core.agents.`, not
`acme.`): a client can cause any module under an allowed prefix to be imported. The
`akgentic-catalog` README says which classes each kind of entry accepts.

Two properties matter operationally:

- **Give every process the same value**: the server, each worker and the `ak-catalog`
  CLI. It is read at **startup only**. If two disagree, one accepts what the other
  refuses. There is deliberately no `AKGENTIC_WORKER_`-prefixed variant: one policy,
  one variable name.
- **The setting authorises; it does not import.** `GET /admin/catalog/model_types`
  lists only the classes the process has **already imported**. Your models normally
  appear because your own wiring imports them; if a module nothing imports should
  appear in the picker, import it from your startup code — nothing imports on a
  prefix's behalf. An empty-looking picker with a correctly-set prefix is therefore
  expected rather than a bug: entries under that prefix still validate and resolve
  normally, because resolution imports on demand. Confirm the prefix took effect from
  the boot log line naming the effective policy:

  ```text
  2026-01-15 09:00:00 INFO     [akgentic.infra.server.app] Catalog model_type allowlist: ('akgentic.core.', …, 'akgentic.catalog.', 'acme.core.agents.')
  ```

## Installation

Published on PyPI. Python 3.12 or newer.

```bash
uv add akgentic-infra
# or
pip install akgentic-infra
```

For database persistence in the community tier, add the matching extra:
`pip install "akgentic-infra[mongo]"` or `pip install "akgentic-infra[postgres]"`
(see [Database persistence](#database-persistence-community-tier)).

That is the whole install. Every other akgentic package — `akgentic-core`,
`akgentic-llm`, `akgentic-tool`, `akgentic-agent`, `akgentic-team`,
`akgentic-catalog` — comes with it as an ordinary dependency, along with
`fastapi`, `typer`, `httpx`, `websockets` and `logfire`. No workspace checkout,
no submodules.

The install covers the **community tier** only. The department and enterprise
tiers are separate distributions (`akgentic-infra-department`,
`akgentic-infra-enterprise`) that implement the same protocols; install the one
matching your deployment alongside this package.

### As part of the framework bundle

`akgentic-framework` is the meta-distribution that pins every akgentic package
at versions built and tested together. Install `akgentic-infra` through it when
you want the release-wide pin rather than a single package:

```bash
pip install "akgentic-framework[infra]"   # this package + the whole set, release-pinned
pip install "akgentic-framework[all]"     # the whole framework
```

Because `akgentic-infra` already depends on every library package, `[infra]` and
`[all]` resolve to the same closure — `[infra]` simply states the intent.

### Working on the package itself

To develop `akgentic-infra` rather than use it, clone the open-source bundle
[akgentic-framework](https://github.com/b12consulting/akgentic-framework), which
carries every package together as submodules:

```bash
git clone git@github.com:b12consulting/akgentic-framework.git
cd akgentic-framework
git submodule update --init
# uncomment the two "SOURCE MODE" blocks in pyproject.toml
uv sync
```

Source mode resolves `akgentic-*` to the local checkouts, editable — which is
what you want here, since a change in this package usually rides on an
unreleased change in a library package below it.

## Development

All commands run from this repository's root:

```bash
# Run all tests
uv run pytest tests/

# Run integration tests (requires API keys in .env)
uv run pytest tests/integration/ -m integration

# Type checking (strict mode)
uv run mypy src/

# Lint
uv run ruff check src/

# Format
uv run ruff format src/
```

Coverage target: **90%** (higher than other packages at 80%).

### Test Markers

| Marker          | Description                                                    |
|-----------------|----------------------------------------------------------------|
| `integration`   | Full server flow tests requiring real LLM and API keys         |
| `llm`           | Tests requiring LLM API keys (auto-skipped when `OPENAI_API_KEY` is absent) |
| `smoke`         | End-to-end smoke tests using `TestModel` (no API key required) |
| `e2e`           | Real end-to-end tests requiring a running server and `OPENAI_API_KEY` |

By default, `integration` tests are excluded (`-m 'not integration'`). Run them explicitly:

```bash
uv run pytest tests/ -m integration
```

## Dependencies

### Akgentic packages

`akgentic-core`, `akgentic-team`, `akgentic-catalog`, `akgentic-agent`, `akgentic-llm`, `akgentic-tool`

### Third-party

| Package             | Purpose                                |
|---------------------|----------------------------------------|
| `fastapi`           | HTTP server framework                  |
| `pydantic-settings` | Environment-based configuration        |
| `typer`             | CLI framework                          |
| `rich`              | Terminal rendering                     |
| `httpx`             | HTTP client (CLI to server)            |
| `websockets`        | WebSocket client and server            |
| `pyyaml`            | YAML persistence (event store, catalog)|
| `logfire`           | Observability and logging              |

## License

This project is licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](https://github.com/b12consulting/akgentic-infra/blob/master/LICENSE).

> **Dual licensing & CLA** — Akgentic is available under the AGPL-3.0 open-source license. A commercial license is also planned for organizations that require alternative terms. Contact [Yuma](https://www.weareyuma.com/en/contact) for more information. External contributions will be accepted once a Contributor License Agreement (CLA) is in place. Until then, please hold off on submitting pull requests.
