"""Run in a fresh enabled GUI session; observe public actions and real GL draws."""
import json
import time
import traceback
from pathlib import Path


def start(report_path, particle_count=2000, timeout=600):
    import dataclasses

    import bpy
    from astro_collision_lab import authoring, runtime, viewport

    report = {"phase": "start", "samples": [], "requested_count": particle_count}
    owner = runtime.controller
    deadline = time.monotonic() + timeout
    old_entries = []
    idle_until = 0

    def snapshot():
        return {"simulation": owner.simulation is not None, "run": owner.run_id,
                "intent": owner.intent, "failed": owner.failed,
                "draws": sum(e["batch"].report()["draws"] for e in old_entries),
                "batches": len(viewport._BATCHES), "retired": len(viewport._RETIRE)}

    def save():
        Path(report_path).write_text(json.dumps(report, indent=2))

    def tick():
        nonlocal old_entries, idle_until
        try:
            assert time.monotonic() < deadline, "live probe timed out"
            phase = report["phase"]
            if phase == "start":
                assert bpy.ops.acl.galaxy_preset() == {"FINISHED"}
                roots = [o for o in bpy.context.scene.objects if o.acl_body.is_galaxy]
                share, extra = divmod(particle_count, len(roots))
                for index, root in enumerate(roots):
                    root.acl_body.particle_count = share + (index < extra)
                root = roots[0]
                colors = {"DISK": (.9, .2, .1, .7), "HALO": (.1, .8, .3, .4),
                          "BULGE": (.3, .4, .9, .6)}
                for obj in root.children:
                    obj.color = colors[obj["acl_component"]]
                root.acl_body.galaxy_type = "ELLIPTICAL"
                authoring.synchronize(bpy.context.scene)
                next(o for o in root.children if o["acl_component"] == "BULGE").color = colors["BULGE"]
                root.acl_body.galaxy_type = "DISK"
                authoring.synchronize(bpy.context.scene)
                root.acl_body.galaxy_type = "LENTICULAR"
                authoring.synchronize(bpy.context.scene)
                actual = {o["acl_component"]: list(o.color) for o in root.children}
                assert all(abs(a-b) < 1e-6 for k, v in colors.items() for a, b in zip(actual[k], v))
                report["colors"] = actual
                cfg, bodies, _ = runtime.authored_scene(bpy.context.scene)
                assert cfg.particle_count == particle_count
                report["companion"] = [dataclasses.asdict(b) for b in bodies
                                       if b.galaxy_id != bodies[0].galaxy_id]
                assert report["companion"], "missing unchanged companion"
                assert bpy.ops.acl.start() == {"FINISHED"}
                report["phase"] = "initial"
            elif phase == "initial" and owner.presented_revision >= 1:
                assert owner.simulation.count == particle_count
                report["initial_count"] = owner.simulation.count
                report["old_run"] = owner.run_id
                old_entries = list(viewport._BATCHES.values())
                next(o for o in bpy.context.scene.objects if o.acl_body.is_galaxy).acl_body.mass *= 1.1
                report["phase"] = "rebuild"
            elif phase == "rebuild":
                report["samples"].append(snapshot())
                assert not owner.failed, owner.error
                if owner.run_id and owner.run_id != report["old_run"] and owner.presented_revision >= 1:
                    assert owner.simulation.count == particle_count
                    _, bodies, _ = runtime.authored_scene(bpy.context.scene)
                    companion = [dataclasses.asdict(b) for b in bodies
                                 if b.galaxy_id != bodies[0].galaxy_id]
                    assert companion == report["companion"], "edit changed companion"
                    report["companion_unchanged"] = True
                    report["replacement_count"] = owner.simulation.count
                    held = [s for s in report["samples"] if not s["simulation"]]
                    assert len(held) >= 2 and held[-1]["draws"] > held[0]["draws"]
                    assert all(s["batches"] >= 1 and s["retired"] == 0 for s in held)
                    report["replacement_run"] = owner.run_id
                    assert bpy.ops.acl.reset() == {"FINISHED"}
                    idle_until = time.monotonic() + 2
                    report["phase"] = "reset_idle"
            elif phase == "reset_idle":
                assert owner.intent == "STOPPED" and owner.simulation is None
                if time.monotonic() >= idle_until:
                    assert not viewport._BATCHES and not viewport._RETIRE
                    report["reset"] = snapshot()
                    assert bpy.ops.acl.start() == {"FINISHED"}
                    report["phase"] = "restarted"
            elif phase == "restarted" and owner.presented_revision >= 1:
                next(o for o in bpy.context.scene.objects if o.acl_body.is_galaxy).acl_body.mass *= 1.01
                report["phase"] = "await_failure"
            elif phase == "await_failure" and owner.simulation is None:
                assert viewport._BATCHES
                owner.fail(RuntimeError("deliberate rebuild retirement probe"))
                report["failure_retired"] = len(viewport._RETIRE)
                idle_until = time.monotonic() + 2
                report["phase"] = "failure_idle"
            elif phase == "failure_idle":
                assert owner.intent == "STOPPED" and owner.failed
                if time.monotonic() >= idle_until:
                    assert not viewport._BATCHES and not viewport._RETIRE
                    report["failure"] = snapshot()
                    report["phase"] = "passed"
                    save()
                    return None
            return .01
        except Exception:  # noqa: BLE001 - preserve timer failures in the qualification report
            report["error"] = traceback.format_exc()
            report["phase"] = "failed"
            save()
            traceback.print_exc()
            return None

    bpy.app.timers.register(tick, first_interval=.1)
    return report
