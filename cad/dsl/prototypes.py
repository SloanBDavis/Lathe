"""Build independent prototype batches inside a single-use OCCT worker."""

from __future__ import annotations

from dataclasses import replace

from cad.kernel import get_kernel

from .context import build_context, current_context


def _snapshot(factory):
    parent = current_context()
    kernel = get_kernel(parent.kernel.capabilities().name)
    try:
        with build_context(kernel, model_file=parent.model_file) as ctx:
            ctx.feature_stack.extend(parent.feature_stack)
            ctx.tag_stack.extend(parent.tag_stack)
            results = []
            for part in factory():
                sid = part.shape_id
                info = ctx.face_provenance_info(sid, prov_id=part._prov_id)
                lineage = [info[i] for i in kernel._face_ids(sid)]
                opts = parent.prototype_options
                if opts is not None:
                    opts = part.mesh_options or opts
                snapshot = kernel._pack_prototype(sid, part.allow_multi_solid, opts)
                results.append((part, lineage, snapshot))
            return results, ctx.expectations, kernel.fallbacks()
    finally:
        kernel.close()


def _restore(batch):
    ctx = current_context()
    kernel = ctx.kernel
    results, expectations, fallbacks = batch
    ctx.expectations.extend(expectations)
    for record in fallbacks:
        kernel._record_fallback(record)
    parts = []
    for part, lineage, snapshot in results:
        sid = kernel._restore_prototype(snapshot)
        node = ctx.record_op("prototype", sid)
        faces = dict(zip(kernel._face_ids(sid), lineage, strict=True))
        ctx.provenance._cache_node_result(node, sid, faces)
        parts.append(replace(part, shape_id=sid, _prov_id=node))
    return tuple(parts)


def build_prototypes(factories):
    """Run pure, independent zero-argument factories returning tuples of new parts.

    Factories must not capture handles, mutate shared state or depend on order.
    Import in declaration order so inspection and rendering allocate the same IDs.
    """
    ctx = current_context()
    run = getattr(ctx.kernel, "_prototype_jobs", None)
    if run is None:
        return {key: fn() for key, fn in factories.items()}
    jobs = tuple(factories.values())
    results = run(lambda index: _snapshot(jobs[index]), len(jobs))
    return dict(zip(factories, map(_restore, results), strict=True))
