# Scheduler Customization Guide

This guide explains how the `py-inference-scheduler` engine works and how you can customize its behavior by designing custom **Scheduler Profiles** in your `scheduler.yaml`.

---

## 1. Scheduling Pipeline Architecture

The scheduler uses a modular pipeline to make routing decisions for each incoming request. A **Scheduler Profile** defines the specific plugins used at each stage of this pipeline:

```mermaid
graph TD
    Request([Incoming Request]) --> FlowControl[1. Flow Control]
    FlowControl --> Filter[2. Filters]
    Filter --> Scorer[3. Scorers]
    Scorer --> Picker[4. Picker]
    Picker --> Route([Selected Replica])
```
*   **Flow Control**: Blocks or throttles routing to a replica that doesn't meet flow control policy.
*   **Filters**: Eliminate replicas that do not meet hard constraints (e.g., matching model names, healthy status).
*   **Scorers**: Assign a numerical score to each remaining replica. Multiple scorers can be combined with weights. The scheduler normalizes scores to `[0, 1]` before applying weights.
*   **Picker**: Selects a single replica from the scored candidates. By default, it picks the highest-scoring replica.

---

## 2. YAML Configuration Schema

The scheduler is configured via a `scheduler.yaml` file. 

*   **Reference Example**: For a production-ready reference, see [scheduler.yaml](../../integration/verl/examples/scheduler.yaml).

### Schema Template

```yaml
profile_handler:
  type: <profile_handler_type_name>
  # (Optional config parameters for the handler)

profiles:
  <profile_name>:
    # (Optional) Filters run sequentially to eliminate replicas.
    # Omit if you do not need hard filtering.
    # Example: exclude saturated replicas when healthy alternatives exist.
    filters:
      - type: saturation
        kv_threshold: 0.95
        waiting_threshold: 16
        
    # Scorers assign normalized, weighted scores to remaining replicas.
    # While technically optional, a profile should typically have at least one scorer.
    scorers:
      - type: <scorer_type_name>
        weight: <float>
        # (Scorer-specific parameters)
        
    # (Optional) Custom picker to choose the final replica from scored candidates.
    # If omitted, the scheduler defaults to selecting the highest-scoring replica.
    picker:
      type: <picker_type_name>
      # (Picker-specific parameters)
      
    # (Optional) Flow control plugin to budget resources and prevent saturation.
    # Omit if you do not want flow-control/preemption gating.
    flow_control:
      type: <flow_control_type_name>
      # (Flow-control-specific parameters)
```

---

## 3. Built-in Plugin Reference

### Profile Handlers (for P/D Disaggregation)
Profile Handlers determine which profile(s) to run for a given request.
*   **`single_profile`**: The default handler. It simply runs all defined profiles and returns the first one that successfully selects an endpoint.

### Filters
Filters eliminate replicas based on hard rules.
*   **`simple`**: Keeps only replicas that have a specific attribute matching a target value.
    *   `key` (string, required): The attribute key to check (e.g., `"model_name"`).
    *   `value` (object, optional): The value to match. If omitted, it acts as a no-op.
*   **`saturation`**: Drops replicas whose KV cache utilization or waiting request count is at or above its threshold. Reads `kv` and `num_waiting_reqs` from the endpoint's `routing_stats` attribute; missing statistics default to zero.
    *   `kv_threshold` (float, default: `0.95`): KV cache utilization threshold, in `(0, 1]`.
    *   `waiting_threshold` (int, default: `16`): Waiting request count threshold; must be positive.
    *   If every replica is saturated, the filter returns the original candidate set so scheduling can continue. Use the `kv_saturation` flow control plugin when requests should wait for capacity instead.
    *   See the [Schema Template](#schema-template) for a configuration example.

### Scorers
Scorers assign scores to replicas. Multiple scorers are normalized and weighted.

#### A. Backpressure-Based (Discourages routing to overloaded replicas)
*   **`least_queue`**: Scores replicas based on their active Ray Serve queue length. Encourages routing to replicas with the fewest active requests.
*   **`waiting_queue`**: Scores replicas based on the number of *waiting* requests in the vLLM engine.
*   **`running_queue`**: Scores replicas based on the number of *running* requests in the vLLM engine.
*   **`kv_cache`**: Scores replicas based on physical KV cache memory utilization. Encourages routing to replicas with more free KV cache.
*   **`queue_length`**: A generic scorer that reads a custom attribute.
    *   `attribute_key` (string, default: `"waiting_queue_size"`): The attribute to read.

#### B. Cache-Based (Encourages routing to maximize cache hits)
*   **`prefix_cache`**: Scores replicas based on how much of the request's prompt matches the prefix cache already loaded on the replica. Crucial for maximizing vLLM/SGLang chunked prefix cache hits.
    *   `block_size` (int, default: `64`): Token block size for hashing.
    *   `max_prefix_blocks` (int, default: `256`): Max blocks to index.
    *   `lru_capacity_per_server` (int, default: `31250`): Cache capacity per replica.
    *   `min_match_ratio` (float, default: `0.0`): Minimum fraction of prompt blocks the best replica must have cached for prefix scores to be used; below it, the request is treated as novel and routed to the least-loaded replicas. The default of `0` disables the threshold, so the least-loaded fallback only fires when no replica has any matching block.
*   **`sticky_session`**: Keeps all turns of a session on one replica (`1.0` for the home replica, `0.0` for all others). Requests without the header get no vote.
    *   `header_name` (string, required): The header that carries the session id. On verl, use `x-rls-session-id`, which the hook sets to the trajectory's request id.
    *   `mode` (string, default: `"stateful"`): `"stateful"` abstains (`0.0` for all replicas) on unseen sessions so companion load scorers (`kv_cache`, `waiting_queue`, `least_queue`) place Turn 1 on the least-loaded replica, then pins later turns to that placement via `pre_request`. `"hash"` uses stateless rendezvous hashing (`sha256(session_id + endpoint)`) for multi-replica routers without shared session state.
    *   `max_sessions` (int, default: `65536`): Maximum tracked sessions in `"stateful"` mode (LRU-evicted).
    *   `spillover_max_prompt_tokens` (int, default: `0`): Optional early-turn spillover cap in `"stateful"` mode (`0` disables spillover). When positive, a seen session whose prompt is `<= spillover_max_prompt_tokens` abstains and migrates when its home replica saturates (`kv >= spillover_kv_threshold` or `num_waiting_reqs >= spillover_waiting_threshold`, defaults `0.92` / `12`) and another replica has KV headroom (`kv <= spillover_target_kv_max`, default `0.65`). Deep turns above the token cap stay pinned to protect prefix caches.

#### C. Generic Scorers (for benchmarking against current RL sampling routing)
*   **`round_robin`**: Cycles through replicas sequentially.
*   **`constant`**: Assigns a static score to all replicas.
    *   `value` (float, required): The score to assign.

### Pickers
Pickers choose the final replica from the scored list.
*   **`max_score`**: Always selects the replica with the highest combined score (default).
*   **`random`**: Introduces entropy by picking randomly from the top $N$ replicas.
    *   `max_num` (int, default: `1`): The size of the top-candidate pool to pick from.

### Flow Control (Gatekeeping)
Flow control plugins prevent replica overload and mid-decoding preemptions by controlling the flow to affected replicas.
*   **`kv_saturation`**: Filters out replicas whose KV token budget has no room for the request, and holds the request while no replica has room. A request needs room for its prompt tokens plus its trajectory's previous output. If the replica that served the trajectory's last turn has room, it is the only replica allowed, since it already holds the trajectory's context. Picking among the allowed replicas is left to the scheduler, which scores them with the profile's scorers.
    *   `default_osl` (int, default: `1024`): Output tokens assumed for a trajectory's first turn, before its real output is known.
    *   `budget_fraction` (float, default: `1.0`): Share of each replica's KV capacity that may be reserved, in (0, 1]. Lower it to leave headroom for KV the ledger does not see.
    *   *More Info*: See the [KV Saturation Guide](../kv_saturation.md).

---

## 4. Example Configuration

Here is an example of a sophisticated `scheduler.yaml` that combines session affinity, prefix caching, backpressure scoring, and KV saturation protection:

```yaml
profile_handler:
  type: single_profile

profiles:
  hybrid_policy:
    scorers:
      # Keep every request of a session on the same replica
      - type: sticky_session
        header_name: x-rls-session-id
        weight: 10.0
      # Heavily favor prefix cache hits for speed
      - type: prefix_cache
        weight: 10.0
        block_size: 64
      # Secondarily favor replicas with lower KV cache utilization
      - type: kv_cache
        weight: 3.0
      # Trivial backpressure check
      - type: least_queue
        weight: 1.0
    picker:
      type: max_score
    flow_control:
      # Admit only where the request's tokens fit in the replica's KV budget
      type: kv_saturation
      default_osl: 512
```
