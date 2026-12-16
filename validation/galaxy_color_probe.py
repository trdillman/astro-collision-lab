"""Blender RNA regression for Galaxy component color across type changes."""
import json
import sys
import traceback
from pathlib import Path
import bpy
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'extension'))
try:
    import astro_collision_lab as addon
    from astro_collision_lab import authoring
    addon.register()
    assert bpy.ops.acl.galaxy_preset() == {'FINISHED'}
    scene = bpy.context.scene
    root = bpy.data.objects['Galaxy A']
    children = {o.get('acl_component'): o for o in root.children}
    colors = {'DISK': (.9, .2, .1, .7), 'HALO': (.1, .8, .3, .4), 'BULGE': (.3, .4, .9, .6)}
    for kind in ('DISK', 'HALO'):
        children[kind].color = colors[kind]
    root.acl_body.galaxy_type = 'ELLIPTICAL'
    authoring.synchronize(scene)
    next(o for o in root.children if o.get('acl_component') == 'BULGE').color = colors['BULGE']
    root.acl_body.galaxy_type = 'DISK'
    authoring.synchronize(scene)
    root.acl_body.galaxy_type = 'LENTICULAR'
    authoring.synchronize(scene)
    actual = {o.get('acl_component'): list(o.color) for o in root.children}
    assert all(all(abs(a-b) < 1e-6 for a,b in zip(actual[k],v)) for k,v in colors.items())
    print('GALAXY_COLOR_PASS', json.dumps(actual))
except Exception:
    traceback.print_exc()
    raise
