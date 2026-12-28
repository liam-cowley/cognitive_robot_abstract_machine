"""
NeDO's fast mode without conditional graph nodes (needs CUDA 12.4): the work between two
decisions is recorded as one graph, the decisions are read by the CPU.
"""

import contextlib, torch, warp as wp
from nedo.solver import graph as G
from nedo.warp_utils import stream_from_torch

REC = None
COUNT = dict(segments=0, replays=0, reads=0, captures=0)


class Recorder:
    def __init__(s, stream):
        s.stream = stream
        s.ws = stream_from_torch(stream)
        s.pool = None
        s.stack = []
        s.ctx = None
        s.keep = []

    def begin(s):
        s.g = torch.cuda.CUDAGraph()
        s.ctx = torch.cuda.graph(
            s.g, stream=s.stream, **({} if s.pool is None else dict(pool=s.pool))
        )
        s.ctx.__enter__()
        wp.capture_begin(stream=s.ws, external=True)

    def end(s):
        s.keep.append(wp.capture_end(stream=s.ws))
        s.ctx.__exit__(None, None, None)
        s.pool = s.pool or s.g.pool()
        s.stack[-1].append(("run", s.g))
        COUNT["segments"] += 1

    def program(s, body):
        s.stack.append([])
        s.begin()
        body()
        s.end()
        return s.stack.pop()

    def branch(s, kind, cond, body):
        t = wp.to_torch(cond)
        s.end()
        p = s.program(body)
        s.stack[-1].append((kind, t, p))
        s.begin()


def execute(p):
    for o in p:
        if o[0] == "run":
            o[1].replay()
            COUNT["replays"] += 1
        elif o[0] == "if":
            COUNT["reads"] += 1
            if o[1].item():
                execute(o[2])
        else:
            while True:
                COUNT["reads"] += 1
                if not o[1].item():
                    break
                execute(o[2])


_if, _while = wp.capture_if, wp.capture_while


def c_if(cond, on_true=None, on_false=None, stream=None, **k):
    if REC is None:
        return _if(cond, on_true, on_false, stream=stream, **k)
    assert on_false is None
    REC.branch("if", cond, on_true)


def c_while(cond, body=None, stream=None, **k):
    if REC is None:
        return _while(cond, body, stream=stream, **k)
    REC.branch("while", cond, body)


wp.capture_if, wp.capture_while = c_if, c_while


class Program:
    def __init__(s, p):
        s.p = p

    def replay(s):
        execute(s.p)


def capture(self, state, control):
    global REC
    COUNT["captures"] += 1
    device = state.positions.device
    self.load(state, control)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    ws = stream_from_torch(stream)
    with (
        torch.cuda.stream(stream),
        wp.ScopedStream(ws, sync_enter=False, sync_exit=False),
    ):
        self._warmup(state, control)
    torch.cuda.current_stream(device).wait_stream(stream)
    self.wp_graph = None
    with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
        REC = r = Recorder(stream)
        try:
            self.graph = Program(r.program(lambda: self._capture_body(ws)))
        finally:
            REC = None
    self.recorder = r
    self.snapshot_source = None


G.IterationGraph._capture_graph = capture
from dataclasses import replace
from physics_simulators.nedo_cloth_engine import NedoClothEngine

_controls = NedoClothEngine._controls


def controls(self, **k):
    return [
        replace(c, pin_targets=None)
        if c.pin_targets is not None and len(c.pin_targets) == 0
        else c
        for c in _controls(self, **k)
    ]


NedoClothEngine._controls = controls
