"""
Hand Motion Generator - Blender Addon
"""

bl_info = {
    "name": "Hand Motion Generator",
    "author": "Your Name",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar > Hand Motion",
    "description": "Generate hand motion for BVH files using AI",
    "category": "Animation",
}

import bpy
import os
from pathlib import Path

from . import generator
from . import ui


def register():
    generator.register()
    ui.register()


def unregister():
    ui.unregister()
    generator.unregister()


if __name__ == "__main__":
    register()

