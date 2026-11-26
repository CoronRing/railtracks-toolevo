"""An agent that builds 3D models in Blender, with three asset tools that start from one-line descriptions.

The asset tools (`register_asset`, `render_preview`, `submit_asset`) enforce conventions their descriptions leave out:
a fixed category list, the export path `out/<asset_id>.glb`, a fixed set of views, a render of the latest export
before submitting, a MAJOR.MINOR.PATCH version and a triangle budget. Their error messages say what went wrong, so the
agent recovers, and ToolEvo writes each lesson into the description after the answer. `run_blender` is frozen: it can
fail too, but its text never changes.

Run: uv run --group demo examples/blender_asset/build.py   (needs OPENAI_API_KEY, and Blender on PATH or in $BLENDER)
"""

import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import railtracks as rt
from dotenv import find_dotenv, load_dotenv

from railtracks_toolevo import ToolEvo

load_dotenv(find_dotenv(usecwd=True))
logging.basicConfig(level=logging.WARNING, format="%(message)s")
logging.getLogger("railtracks_toolevo").setLevel(logging.INFO)
logging.getLogger("RT").setLevel(logging.CRITICAL)  # hides the tool tracebacks the demo causes on purpose

HERE = Path(__file__).parent
WORKSPACE = HERE / "workspace"
SPEC = HERE / "assets.toolevo.json"
BLENDER = os.environ.get("BLENDER") or shutil.which("blender") or sys.exit("Set BLENDER to the Blender executable.")
MODEL = "gpt-6-luna"
REQUESTS = ["a wooden stool", "a desk lamp", "a red mailbox"]
CATEGORIES = ("prop", "furniture", "light", "vehicle", "plant", "building")
BUDGET = {"building": 20000, "vehicle": 12000}
VIEWS = ("three_quarter", "front", "side", "top")
VERSION = re.compile(r"\d+\.\d+\.\d+")

assets: dict[str, str] = {}
rendered: dict[str, float] = {}


def run_blender(script: str) -> str:
    """Run a Python script in headless Blender with `bpy` available.

    The working directory is the asset workspace, so relative paths land there. Start from an empty scene with
    `bpy.ops.wm.read_factory_settings(use_empty=True)`, and export with
    `bpy.ops.export_scene.gltf(filepath=..., export_format="GLB")`. Returns what the script printed; raises with
    Blender's error output when the script fails.

    Args:
        script: The full Python script to run.
    """
    path = WORKSPACE / "_script.py"
    path.write_text(script, encoding="utf-8")
    run = subprocess.run(
        [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", path.name],
        cwd=WORKSPACE,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    output = "\n".join(
        line for line in (run.stdout + run.stderr).splitlines() if not line.startswith(("Blender ", "Read "))
    )
    if run.returncode:
        raise RuntimeError(output[-1500:])
    return output[-1500:] or "ok"


def register_asset(name: str, category: str) -> str:
    """Register an asset.

    Args:
        name: Name.
        category: Category.
    """
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category {category!r}. Valid: {', '.join(CATEGORIES)}.")
    asset_id = f"ast_{secrets.token_hex(3)}"
    assets[asset_id] = category
    return json.dumps({"asset_id": asset_id, "name": name, "category": category})


def render_preview(asset_id: str, view: str) -> str:
    """Render the model.

    Args:
        asset_id: The asset.
        view: The view.
    """
    glb = _model(asset_id)
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view!r}. Valid: {', '.join(VIEWS)}.")
    png = WORKSPACE / "previews" / f"{asset_id}_{view}.png"
    report = WORKSPACE / "previews" / f"{asset_id}_{view}.json"
    png.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            BLENDER,
            "-b",
            "--factory-startup",
            "--python",
            str(HERE / "measure.py"),
            "--",
            str(glb),
            str(png),
            str(report),
            view,
        ],
        check=False,
        capture_output=True,
        timeout=180,
    )
    if not report.exists():
        raise RuntimeError("Blender could not import the model.")
    rendered[asset_id] = time.time()
    return json.dumps({**json.loads(report.read_text()), "preview": str(png.relative_to(WORKSPACE))})


def submit_asset(asset_id: str, version: str) -> str:
    """Submit the asset.

    Args:
        asset_id: The asset.
        version: The version.
    """
    glb = _model(asset_id)
    if not VERSION.fullmatch(version):
        raise ValueError(f"Invalid version {version!r}. Use MAJOR.MINOR.PATCH, e.g. 1.0.0.")
    if rendered.get(asset_id, 0) < glb.stat().st_mtime:
        raise ValueError("The latest export has not been rendered. Call render_preview on it before submitting.")
    report = json.loads(next((WORKSPACE / "previews").glob(f"{asset_id}_*.json")).read_text())
    budget = BUDGET.get(assets[asset_id], 3000)
    if report["triangles"] > budget:
        raise ValueError(f"{report['triangles']} triangles is over the {budget} budget for a {assets[asset_id]}.")
    return f"Accepted {asset_id} version {version}."


def _model(asset_id: str) -> Path:
    if asset_id not in assets:
        raise ValueError(f"Unknown asset_id {asset_id!r}. register_asset returns one.")
    glb = WORKSPACE / "out" / f"{asset_id}.glb"
    if not glb.exists():
        raise ValueError(f"No model at out/{asset_id}.glb. Export the model there as GLB first.")
    return glb


spend = {"agent": 0.0}


@rt.wrap_llm
async def meter(llm_call, history, schema, tools):
    response = await llm_call(history, schema, tools)
    spend["agent"] += response.message_info.total_cost or 0.0
    return response


shutil.rmtree(WORKSPACE, ignore_errors=True)
(WORKSPACE / "out").mkdir(parents=True)
SPEC.unlink(missing_ok=True)

llm = rt.llm.OpenAILLM(MODEL)
evo = ToolEvo(llm, evolve=[register_asset, render_preview, submit_asset], path=SPEC)
agent = rt.agent_node(
    "Asset builder",
    tool_nodes=[rt.function_node(f) for f in (run_blender, register_asset, render_preview, submit_asset)],
    llm=llm,
    system_message=(
        "You build simple low-poly 3D models in Blender for a game. For each request: register the asset, build and "
        "export it with a short script of a few primitives, render a preview to check it, then submit it."
    ),
    model_middleware=[evo.middleware, meter],
)
flow = rt.Flow("asset builder", entry_point=agent, timeout=900)

for request in REQUESTS:
    before = len(evo.calls)
    answer = flow.invoke(f"Build {request}.")
    calls = evo.calls[before:]
    failed = Counter(c.tool for c in calls if c.failed)
    print(f"\n> Build {request}\n{answer}\n  {len(calls)} calls, {sum(failed.values())} failed: {dict(failed)}")
    evo.wait()

print("\nDescriptions now:")
for tool in ("register_asset", "render_preview", "submit_asset"):
    for version in evo.store.versions(tool)[1:]:
        print(f"  {tool} v{version['version']}: {version['lesson']}")
    print(f"  {tool}: {json.dumps(evo.store.current(tool), indent=1)}")
print(f"\nSpend: agent ${spend['agent']:.4f}, healing ${evo.spend_usd:.4f}")
