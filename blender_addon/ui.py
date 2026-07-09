"""
Blender UI for Hand Motion Generator
"""
import bpy
from bpy.props import StringProperty, IntProperty, FloatProperty
from bpy.types import Operator, Panel, PropertyGroup
from pathlib import Path


class HandMotionGeneratorProperties(PropertyGroup):
    
    input_bvh: StringProperty(
        name="Input BVH",
        description="Select a BVH file to add hand motion",
        subtype='FILE_PATH',
        default=""
    )
    
    num_inference_steps: IntProperty(
        name="Inference Steps",
        description="Number of diffusion sampling steps (higher = better quality, slower)",
        default=50,
        min=10,
        max=200
    )
    
    guidance_scale: FloatProperty(
        name="Guidance Scale",
        description="Classifier-free guidance strength (1.0 = default, >1.0 = stronger body conditioning)",
        default=1.0,
        min=0.0,
        max=5.0
    )
    
    seed: IntProperty(
        name="Random Seed",
        description="Random seed for generation (for reproducibility)",
        default=0,
        min=0
    )


class HANDMOTION_OT_load_original(Operator):
    bl_idname = "handmotion.load_original"
    bl_label = "Load Original Motion"
    bl_description = "Load the original BVH file with full hand motion"
    bl_options = {'REGISTER', 'UNDO'}
    
    def execute(self, context):
        props = context.scene.handmotion_props
        
        if not props.input_bvh:
            self.report({'ERROR'}, "Please select an input BVH file")
            return {'CANCELLED'}
        
        input_path = Path(props.input_bvh)
        if not input_path.exists():
            self.report({'ERROR'}, f"File not found: {props.input_bvh}")
            return {'CANCELLED'}
        
        try:
            self.report({'INFO'}, f"Loading original BVH: {input_path.name}")
            bpy.ops.import_anim.bvh(filepath=str(input_path), global_scale=0.01)
            self.report({'INFO'}, f"✓ Loaded: {input_path.name}")
        except Exception as e:
            self.report({'ERROR'}, f"Failed to load BVH: {str(e)}")
            return {'CANCELLED'}
        
        return {'FINISHED'}


class HANDMOTION_OT_load_body_only(Operator):
    bl_idname = "handmotion.load_body_only"
    bl_label = "Load Body Only"
    bl_description = "Load BVH with hands removed (clean body motion)"
    bl_options = {'REGISTER', 'UNDO'}
    
    def execute(self, context):
        props = context.scene.handmotion_props
        
        if not props.input_bvh:
            self.report({'ERROR'}, "Please select an input BVH file")
            return {'CANCELLED'}
        
        input_path = Path(props.input_bvh)
        if not input_path.exists():
            self.report({'ERROR'}, f"File not found: {props.input_bvh}")
            return {'CANCELLED'}
        
        try:
            from .generator import HandMotionGenerator
            
            generator = HandMotionGenerator.get_instance()
            
            self.report({'INFO'}, f"Processing {input_path.name}...")
            
            body_rot, body_pos = generator.preprocess_full_bvh_to_body(str(input_path))
            
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='_body_only.bvh', delete=False) as tmp_file:
                temp_path = tmp_file.name
            
            body_export = generator.body_template.copy()
            body_export.rotations = body_rot
            body_export.positions = body_pos
            body_export.export(temp_path)
            
            self.report({'INFO'}, f"Importing body-only motion...")
            bpy.ops.import_anim.bvh(filepath=temp_path, global_scale=0.01)
            
            import os
            os.unlink(temp_path)
            
            self.report({'INFO'}, f"✓ Loaded body-only motion from {input_path.name}")
            
        except Exception as e:
            self.report({'ERROR'}, f"Failed to process BVH: {str(e)}")
            import traceback
            traceback.print_exc()
            return {'CANCELLED'}
        
        return {'FINISHED'}


class HANDMOTION_OT_generate(Operator):
    bl_idname = "handmotion.generate"
    bl_label = "Generate Hand Motion"
    bl_description = "Generate AI hand motion and import to scene"
    bl_options = {'REGISTER', 'UNDO'}
    
    def execute(self, context):
        props = context.scene.handmotion_props
        wm = context.window_manager
        
        if not props.input_bvh:
            self.report({'ERROR'}, "Please select an input BVH file")
            return {'CANCELLED'}
        
        input_path = Path(props.input_bvh)
        if not input_path.exists():
            self.report({'ERROR'}, f"File not found: {props.input_bvh}")
            return {'CANCELLED'}
        
        try:
            from .generator import HandMotionGenerator
            
            generator = HandMotionGenerator.get_instance()
            
            if not generator.initialized:
                self.report({'INFO'}, "Initializing model... This may take a moment.")
                wm.progress_begin(0, 100)
                wm.progress_update(0)
                generator.initialize(device='cuda')
                wm.progress_end()
            
            def progress_callback(current, total, message):
                progress = int(100 * current / total) if total > 0 else 0
                wm.progress_update(progress)
                bpy.context.view_layer.update()
            
            wm.progress_begin(0, 100)
            
            self.report({'INFO'}, f"Generating hand motion for {input_path.name}...")
            
            output_path = generator.process_bvh(
                input_bvh_path=str(input_path),
                num_inference_steps=props.num_inference_steps,
                guidance_scale=props.guidance_scale,
                seed=props.seed,
                progress_callback=progress_callback
            )
            
            wm.progress_end()
            
            self.report({'INFO'}, f"Importing {Path(output_path).name} to scene...")
            bpy.ops.import_anim.bvh(filepath=output_path, global_scale=0.01)
            
            self.report({'INFO'}, f"✓ Success! Generated: {Path(output_path).name}")
            
        except Exception as e:
            wm.progress_end()
            self.report({'ERROR'}, f"Generation failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return {'CANCELLED'}
        
        return {'FINISHED'}


class HANDMOTION_OT_initialize(Operator):
    bl_idname = "handmotion.initialize"
    bl_label = "Initialize Model"
    bl_description = "Pre-load the AI model into memory (optional, will auto-load on first use)"
    bl_options = {'REGISTER'}
    
    def execute(self, context):
        wm = context.window_manager
        
        try:
            from .generator import HandMotionGenerator
            
            generator = HandMotionGenerator.get_instance()
            
            if generator.initialized:
                self.report({'INFO'}, "Model already initialized")
            else:
                self.report({'INFO'}, "Initializing model... Please wait.")
                
                wm.progress_begin(0, 100)
                wm.progress_update(10)
                
                generator.initialize(device='cuda')
                
                wm.progress_update(100)
                wm.progress_end()
                
                self.report({'INFO'}, "✓ Model initialized successfully")
            
        except Exception as e:
            wm.progress_end()
            self.report({'ERROR'}, f"Initialization failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return {'CANCELLED'}
        
        return {'FINISHED'}


class HANDMOTION_PT_panel(Panel):
    bl_label = "Hand Motion Generator"
    bl_idname = "HANDMOTION_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Hand Motion'
    
    def draw(self, context):
        layout = self.layout
        props = context.scene.handmotion_props
        
        box = layout.box()
        box.label(text="AI Hand Motion Generator", icon='HAND')
        
        layout.separator()
        layout.label(text="1. Select BVH File:", icon='FILE')
        layout.prop(props, "input_bvh", text="")
        
        layout.separator()
        layout.label(text="2. Load Animation:", icon='IMPORT')
        
        col = layout.column(align=True)
        col.scale_y = 1.3
        row = col.row(align=True)
        row.operator("handmotion.load_original", icon='ARMATURE_DATA', text="Load Original")
        row.operator("handmotion.load_body_only", icon='BONE_DATA', text="Load Body Only")
        
        layout.separator()
        layout.label(text="3. Generation Parameters:", icon='SETTINGS')
        
        col = layout.column(align=True)
        col.prop(props, "num_inference_steps")
        col.prop(props, "guidance_scale")
        col.prop(props, "seed")
        
        layout.separator()
        layout.label(text="4. Generate:", icon='PLAY')
        
        row = layout.row()
        row.scale_y = 1.5
        row.operator("handmotion.generate", icon='SHADERFX', text="Generate Hand Motion")
        
        layout.separator()
        layout.separator()
        
        box = layout.box()
        box.label(text="Tools:", icon='TOOL_SETTINGS')
        box.operator("handmotion.initialize", icon='DOWNLOADCLOUD', text="Pre-load AI Model")
        
        layout.separator()
        box = layout.box()
        box.label(text="Workflow:", icon='INFO')
        col = box.column(align=True)
        col.scale_y = 0.8
        col.label(text="① Select BVH file")
        col.label(text="② Load original or body-only")
        col.label(text="③ Adjust parameters (optional)")
        col.label(text="④ Generate hand motion")
        col.label(text="")
        col.label(text="Output: {filename}_add_hand.bvh")


def register():
    bpy.utils.register_class(HandMotionGeneratorProperties)
    bpy.utils.register_class(HANDMOTION_OT_load_original)
    bpy.utils.register_class(HANDMOTION_OT_load_body_only)
    bpy.utils.register_class(HANDMOTION_OT_generate)
    bpy.utils.register_class(HANDMOTION_OT_initialize)
    bpy.utils.register_class(HANDMOTION_PT_panel)
    
    bpy.types.Scene.handmotion_props = bpy.props.PointerProperty(type=HandMotionGeneratorProperties)


def unregister():
    del bpy.types.Scene.handmotion_props
    
    bpy.utils.unregister_class(HANDMOTION_PT_panel)
    bpy.utils.unregister_class(HANDMOTION_OT_initialize)
    bpy.utils.unregister_class(HANDMOTION_OT_generate)
    bpy.utils.unregister_class(HANDMOTION_OT_load_body_only)
    bpy.utils.unregister_class(HANDMOTION_OT_load_original)
    bpy.utils.unregister_class(HandMotionGeneratorProperties)

