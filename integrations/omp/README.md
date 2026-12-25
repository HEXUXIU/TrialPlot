# Oh My Pi planner

The pinned OMP SDK runs an isolated in-memory session without shell, file, browser or MCP tools. Only the user goal and a fixed catalog are sent. The selected provider may bill for requests. Use an already authorized provider, or the loopback fixture below.

```sh
cd integrations/omp
bun install --frozen-lockfile
bun plan.ts --smoke-sdk
bun plan.ts --model provider/model-id "Train a handwritten digit classifier" > plan.json
cd ../..
python -m agentic_automl run --goal "Train a handwritten digit classifier" --plan integrations/omp/plan.json --output runs/planned
```

Use Bun >=1.4.4 and configure the exact provider/model in [OMP](https://github.com/can1357/oh-my-pi/blob/main/docs/sdk.md). `AUTOML_OMP_AGENT_DIR` can select a separate authorized OMP configuration directory. This session is not an operating-system sandbox; trust the OMP SDK and the chosen provider. The training runner is a separate local process and always validates the plan. A planner failure is explicit; it does not silently switch to another model.

The local runner accepts one `dataset` field and one `strategy` field in an
UTF-8 JSON file of at most 4096 bytes. Repeated fields are refused before
training, even if the values agree. Fix the plan rather than relying on
which value a JSON parser would keep.

On a runner with a read-only home directory, run the smoke test with a temporary writable home. The SDK may initialize local state even when no live prompt is sent. The loopback procedure below does this automatically.

## No-network-provider smoke test

```sh
cd integrations/omp
(
set -eu
D="$(mktemp -d)"
P=
trap '[ -z "$P" ] || kill "$P" 2>/dev/null || true; rm -rf "$D"' EXIT
mkdir "$D/home"
cp models.fixture.yml "$D/models.yml"
export HOME="$D/home"
bun install --frozen-lockfile
bun plan.ts --smoke-sdk
python mock_provider.py 18473 > "$D/provider.log" 2>&1 &
P=$!
sleep 1
if ! kill -0 "$P" 2>/dev/null; then
  cat "$D/provider.log" >&2
  exit 1
fi
AUTOML_OMP_AGENT_DIR="$D" bun plan.ts --model fixture/fixture-model "Train a digits classifier" > "$D/plan.json"
cat "$D/plan.json"
cd ../..
python -m agentic_automl run --goal "Train a digits classifier" --plan "$D/plan.json" --output "runs/fixture-${D##*/}" --budget 100
)
```

This deliberately returns a fixed JSON plan, testing protocol, isolation configuration and plan handoff but not planner intelligence.

### Network boundary

Tool restrictions and an in-memory session are **not an outbound
network restriction**. A December 25 attempt to repeat this integration
with a real local model was stopped after a safety check flagged an
unexpected non-loopback destination (`api.kilo.ai`) during the
installation/smoke sequence. Static inspection found Kilo provider
descriptors in the pinned dependency; this does not prove which code
made a request or what was sent. No completed real-model OMP trial
is claimed, and the flagged sequence was not retried. Inspect and
explicitly constrain provider discovery and network access before
using this SDK with private goals. The independent
[local catalog adapter](../../docs/local-catalog-planner.md) does
not run OMP or invoke external provider discovery.
