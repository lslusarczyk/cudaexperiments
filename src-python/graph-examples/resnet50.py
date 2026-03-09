# shows real influence on production inference without using Eager Mode
# model -> torch.compile -> with or without CUDA graphs
# these are image classificatoin models

import torch
import torchvision.models as models
import time
import argparse

parser = argparse.ArgumentParser(description="Testing CUDA/SYCL Graphs.")
parser.add_argument("--graphs", action="store_true", help="Use CUDA Graphs.")
parser.add_argument("--profiler", action="store_true", help="Use profiler.")
parser.add_argument("--logs", action="store_true", help="Log if cuda graphs are used or not.")  # alternatively set TORCH_LOGS="inductor,cuda_graphs"
parser.add_argument("--autographs", action="store_true", help="Automatic use of graphs in torch.compile and with kernel fusions")
parser.add_argument("--compile", action="store_true", help="Call compile on model")
parser.add_argument("--iter", type=int, default=3000, help="Number of iterations")
parser.add_argument("--device", type=str, choices=['xpu', 'cuda'], default='xpu', help="Which backend to use.")
parser.add_argument("--model", type=str, choices=['resnet', 'transformer', 'retina'], default='resnet', help="Which model to use.")
parser.add_argument("--retina-size", type=int, default=224, help="retina input size")
parser.add_argument("--skip-consistency-check", action="store_true", help="Skip graph vs eager consistency check when using --graphs.")
args = parser.parse_args()


def _compare_outputs(ref, graph_out, *, rtol=1e-2, atol=1e-3, name="output"):
    """Compare reference (eager) and graph outputs. Raises AssertionError on mismatch."""
    if isinstance(ref, torch.Tensor):
        ok = (
            torch.allclose(ref, graph_out, rtol=rtol, atol=atol)
            if ref.is_floating_point()
            else torch.equal(ref, graph_out)
        )
        assert ok, f"{name}: graph output does not match eager (rtol={rtol}, atol={atol})"
        return
    if isinstance(ref, (list, tuple)):
        assert len(ref) == len(graph_out), f"{name}: length mismatch {len(ref)} vs {len(graph_out)}"
        for i, (r, g) in enumerate(zip(ref, graph_out)):
            if isinstance(r, dict):
                assert set(r.keys()) == set(g.keys()), f"{name}[{i}]: dict keys mismatch"
                for k in r:
                    if isinstance(r[k], torch.Tensor):
                        ok = (
                            torch.allclose(r[k], g[k], rtol=rtol, atol=atol)
                            if r[k].is_floating_point()
                            else torch.equal(r[k], g[k])
                        )
                        assert ok, f"{name}[{i}].{k}: graph does not match eager"
                    else:
                        assert r[k] == g[k], f"{name}[{i}].{k}: graph does not match eager"
            else:
                _compare_outputs(r, g, rtol=rtol, atol=atol, name=f"{name}[{i}]")
        return
    raise TypeError(f"{name}: unsupported output type {type(ref)}")


torch.set_float32_matmul_precision('high')

class Backend:
    def __init__(self):
        if args.device == 'cuda':
            self.synchronize = torch.cuda.synchronize
            self.create_graph = torch.cuda.CUDAGraph
            self.graph = torch.cuda.graph
            self.empty_cache = torch.cuda.empty_cache
        elif args.device == 'xpu':
            assert torch.xpu.is_available()
            self.synchronize = torch.xpu.synchronize
            self.create_graph = torch.xpu.XPUGraph
            self.graph = torch.xpu.graph
            self.empty_cache = torch.xpu.empty_cache
        else:
            raise RuntimeError(f"unknown backend {args.device}")


backend = Backend()

if args.logs:
    import torch._logging
    import logging
    # TORCHINDUCTOR_CUDA_GRAPHS=1 <- force graphs ??
    # https://docs.pytorch.org/docs/stable/generated/torch._logging.set_logs.html
    torch._logging.set_logs(graph_breaks=True)

if args.model == 'resnet':
    # CNN - convolutional net
    print("resnet50 model to device")
    model = models.resnet50().to(args.device).eval()
elif args.model == 'transformer':
    import timm
    # vit: Vision Transformer
    # base: model size
    # patch16; spliting image into 16x16 patches (14x14 patches grid)
    # 224: expected image resolution
    # like in NLP: layernorm, attention, matmul, softmax, matmul, mlp. gelu - many small kernels
    
    model = timm.create_model("vit_base_patch16_224", pretrained=True).to(args.device).eval()
elif args.model == 'retina':
    model = models.detection.retinanet_resnet50_fpn(pretrained=True).to(args.device).eval()
else:
    raise RuntimeError(f"unknown model {args.model}")


if args.autographs:
    print("compile it with reduce-overhead")
    torch.compile(model, mode="reduce-overhead")
elif args.compile:
    print("compile it")
    model = torch.compile(model)
else:
    print("skipping compile")

# look for https://docs.pytorch.org/docs/stable/generated/torch.compile.html
# torch._inductor.list_mode_options()
# see options, in particular
# triton.cudagraphs which will reduce the overhead of python with CUDA graphs

print("fill random")  # one image in a batch 3 channels, 224x224 pixels
if args.model == 'retina':
    size =  args.retina_size
    static_x = torch.randn(3,size,size,device=args.device)
    x = [static_x]
    is_list_input = True
else:
    x = torch.randn(1, 3, 224, 224, device=args.device)
    is_list_input = False

schedule = torch.profiler.schedule(
    wait=10, warmup=20, active=60, repeat=1)

print("warmup")
for _ in range(50):
    model(x)
    
print("synchronize after warmup")
backend.synchronize()
backend.empty_cache()

N = args.iter

if args.graphs:
    if not args.skip_consistency_check:
        ref_y = model(x)
        backend.synchronize()

    print("prepare graph")
    g = backend.create_graph()

    if is_list_input:
        static_x = [x[0].clone()]
    else:
        static_x = x.clone()

    with backend.graph(g):
        static_y = model(static_x)

    if not args.skip_consistency_check:
        _compare_outputs(ref_y, static_y, name="graph vs eager")
        print("consistency check passed (graph vs eager)")

    print(f"graph case: start {N} iterations measured")
    start = time.time()

    if args.profiler:
        with torch.profiler.profile(schedule=schedule, acc_events=True, activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(N):
                if is_list_input:
                    static_x[0].copy_(x[0])
                else:
                    static_x.copy_(x)
                g.replay()
                prof.step()
    else:
        for _ in range(N):
            if is_list_input:
                static_x[0].copy_(x[0])
            else:
                static_x.copy_(x)
            g.replay()
            
else:
    
    print(f"non-graph case, start {N} iterations measured")
    start = time.time()

    if args.profiler:
        with torch.profiler.profile(schedule=schedule, acc_events=True, activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(N):
                model(x)
                prof.step()
    else:
        for _ in range(N):
            model(x)
        

backend.synchronize()
end_time = time.time()

if args.profiler:
    print(prof.key_averages().table(sort_by="self_cuda_time_total"))

print(f"Latency: {1000*(end_time - start)/N:.3f} msec")

