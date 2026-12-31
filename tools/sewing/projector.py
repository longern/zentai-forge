"""Exercise the application's actual WGSL projector on synthetic support cones.

Uses only a local, in-memory page. The upper error applies to the sampled
non-degenerate cases, not to every possible floating-point intersection.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from accept import root, write
from benchmark import launch_args, url
from playwright.sync_api import sync_playwright
from verify import norm, require

code = (
    (root / "src/simulation/stitchGPU.ts").read_text().split("const code = `")[1].split("`")[0]
    + """
@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=arrayLength(&nodes)){return;}
 let n=nodes[i];let d=cur[i].xyz;
 var q=d-min(dot(d,n.normal),0.)*n.normal;
 var stop=arrayLength(&support);
 if(i+1u<arrayLength(&nodes)){stop=nodes[i+1u].links.w;}
 if(n.links.w<stop){q=feasibleStep(d,q,n,stop);}
 old[i]=vec4f(q, 1.);
}
"""
)
# For each convex set choose a feasible point q, then step backwards
# along a non-negative combination of its active normals. The unique
# solution of the Euclidean projection of that query is exactly q.
rng = np.random.default_rng(114)
N = 8000
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
x = np.zeros((N, 4), np.float32)
y = np.zeros((N, 3))
nodes = np.zeros((N, 12), np.float32)
sup = [np.zeros(4)]
for i in range(N):
    m = rng.integers(0, 25)
    n = unit(rng.normal(size=(1 + m, 3)))
    active = np.arange(m + 1) < rng.integers(1, min(m + 2, 5))
    q = rng.normal(size=3) * 5.0
    q -= n[0] * (q @ n[0])
    w = rng.uniform(0.04, 3.0, m + 1) * active
    h = n @ q - (~active) * rng.uniform(0.05, 2.0, m + 1)
    b = np.c_[n, h]
    g = q - w @ n
    x[i, :3] = g
    y[i] = q
    nodes[i, 4:7] = n[0]
    nodes.view(np.uint32)[i, 11] = len(sup)
    sup.extend(rng.permutation(b[1:]))
sup = np.array(sup, np.float32)
js = """async ({code,N})=>{
 const a=await navigator.gpu.requestAdapter(); const g=await a.requestDevice()
 const m=g.createShaderModule({code})
 const p=await g.createComputePipelineAsync({layout:'auto',compute:{module:m,entryPoint:'evaluate'}})
 let es=[],size=16*N
 for(let i of [1,3,4,6]){
  let d=await (await fetch('/q'+i)).arrayBuffer()
  let v=g.createBuffer({size:d.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST})
  g.queue.writeBuffer(v,0,d)
  es.push({binding:i,resource:{buffer:v}})
 }
 let bind=g.createBindGroup({layout:p.getBindGroupLayout(0),entries:es})
 let read=g.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})
 let cmd=g.createCommandEncoder();let pass=cmd.beginComputePass()
 pass.setPipeline(p);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(Math.ceil(N/64));pass.end()
 cmd.copyBufferToBuffer(es[2].resource.buffer,0,read,0,size)
 g.queue.submit([cmd.finish()]); await read.mapAsync(GPUMapMode.READ)
 return Array.from(new Float32Array(read.getMappedRange()))
}"""


def get(a):
    if a.request.url == url + "/":
        a.fulfill(body="<html></html>", content_type="text/html")
    else:
        data = {"1": nodes, "3": x, "4": x, "6": sup}[a.request.url[-1]]
        a.fulfill(body=data.tobytes(), content_type="application/octet-stream")


def verify_residency(page):
    """Compare live solving and the last motion sample to independent restarts."""
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "solver.js"
        subprocess.run(
            [
                root / "node_modules/.bin/rolldown",
                Path(__file__).with_name("residency.ts"),
                "-f",
                "iife",
                "-o",
                script,
            ],
            cwd=root,
            check=True,
        )
        page.add_script_tag(content=script.read_text())
        return page.evaluate("() => window.testSolver()")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--chromium")
    cli.add_argument("--swiftshader", action="store_true")
    args = cli.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium, args=launch_args(args))
        page = browser.new_page()
        page.route("**/*", get)
        page.goto(url + "/")
        z = np.array(page.evaluate(js, dict(code=code, N=N))).reshape(N, 4)
        residency = verify_residency(page)
        browser.close()
        require((z[:, 3] == 1.0).all() and np.isfinite(z).all(), "unfinished GPU projection")
        error = norm(y - z[:, :3])
        summary = dict(
            count=N,
            seed=114,
            medianMm=float(np.median(error)),
            p99Mm=float(np.percentile(error, 99)),
            maxMm=float(error.max()),
            residency=residency,
            passed=bool(error.max() <= 0.001 and residency["passed"]),
        )
        write(args.output, summary)
        print("Synthetic projection", summary)
        require(summary["passed"], "projection accuracy")
