#!/usr/bin/env python3
"""
Blender STL Decimation Script
Usage: blender --background --python this_script.py -- input_folder output_folder ratio
"""

import bpy
import bmesh
import os
import sys
from pathlib import Path

def enable_stl_addon():
    """Enable STL import/export addon"""
    try:
        import addon_utils
        addon_utils.enable("io_mesh_stl", default_set=True, persistent=True)
        return True
    except:
        return False

def clear_scene():
    """Clear all objects from scene"""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False, confirm=False)

def read_stl_binary(filepath):
    """Manual binary STL reader as fallback"""
    import struct
    
    with open(filepath, 'rb') as f:
        # Skip 80-byte header
        f.seek(80)
        # Read triangle count
        triangle_count = struct.unpack('<I', f.read(4))[0]
        
        vertices = []
        faces = []
        vertex_map = {}
        vertex_index = 0
        
        for i in range(triangle_count):
            # Skip normal vector (12 bytes)
            f.read(12)
            
            # Read triangle vertices
            triangle = []
            for j in range(3):
                x, y, z = struct.unpack('<fff', f.read(12))
                vertex = (x, y, z)
                
                if vertex not in vertex_map:
                    vertex_map[vertex] = vertex_index
                    vertices.append(vertex)
                    vertex_index += 1
                
                triangle.append(vertex_map[vertex])
            
            faces.append(triangle)
            # Skip attribute byte count (2 bytes)
            f.read(2)
    
    return vertices, faces

def write_stl_binary(filepath, mesh_obj):
    """Manual binary STL writer"""
    import struct
    
    # Get mesh data
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    
    triangles = []
    for face in bm.faces:
        if len(face.verts) == 3:
            triangle = [v.co[:] for v in face.verts]
            triangles.append(triangle)
    
    bm.free()
    
    with open(filepath, 'wb') as f:
        # Write header
        header = b'Binary STL file created by Blender'
        header += b'\x00' * (80 - len(header))
        f.write(header)
        
        # Write triangle count
        f.write(struct.pack('<I', len(triangles)))
        
        # Write triangles
        for triangle in triangles:
            # Calculate normal (simple cross product)
            v1, v2, v3 = triangle
            normal = [0.0, 0.0, 0.0]  # Let the reader calculate
            
            # Write normal
            f.write(struct.pack('<fff', *normal))
            
            # Write vertices
            for vertex in triangle:
                f.write(struct.pack('<fff', *vertex))
            
            # Write attribute byte count
            f.write(struct.pack('<H', 0))

def import_stl(filepath):
    """Import STL with fallback methods"""
    try:
        # Method 1: Use Blender's STL importer
        if hasattr(bpy.ops.import_mesh, 'stl'):
            bpy.ops.import_mesh.stl(filepath=str(filepath))
            return bpy.context.active_object
    except Exception as e:
        print(f"Standard STL import failed: {e}")
    
    try:
        # Method 2: Manual STL reading
        print("Trying manual STL import...")
        vertices, faces = read_stl_binary(filepath)
        
        # Create mesh
        mesh = bpy.data.meshes.new(f"imported_{Path(filepath).stem}")
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        
        # Create object
        obj = bpy.data.objects.new(f"obj_{Path(filepath).stem}", mesh)
        bpy.context.collection.objects.link(obj)
        
        return obj
        
    except Exception as e:
        print(f"Manual STL import failed: {e}")
        return None

def export_stl(obj, filepath):
    """Export STL with fallback methods"""
    try:
        # Method 1: Use Blender's STL exporter
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        
        if hasattr(bpy.ops.export_mesh, 'stl'):
            bpy.ops.export_mesh.stl(
                filepath=str(filepath),
                use_selection=True,
                global_scale=1.0,
                ascii=False
            )
            return True
    except Exception as e:
        print(f"Standard STL export failed: {e}")
    
    try:
        # Method 2: Manual STL writing
        print("Trying manual STL export...")
        write_stl_binary(filepath, obj)
        return True
        
    except Exception as e:
        print(f"Manual STL export failed: {e}")
        return False

def decimate_mesh(obj, ratio):
    """Apply decimate modifier to object"""
    # Ensure object is active and selected
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    
    # Add decimate modifier
    modifier = obj.modifiers.new(name="Decimate", type='DECIMATE')
    modifier.ratio = ratio
    modifier.decimate_type = 'COLLAPSE'
    
    # Apply modifier
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier="Decimate")
    
    return obj

def process_stl_files(input_folder, output_folder, decimate_ratio):
    """Process all STL files in folder"""
    
    # Enable STL addon
    addon_enabled = enable_stl_addon()
    if not addon_enabled:
        print("Warning: STL addon not enabled, using fallback methods")
    
    # Create output folder
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Find STL files
    input_path = Path(input_folder)
    stl_files = list(input_path.glob("*.stl")) + list(input_path.glob("*.STL"))
    
    if not stl_files:
        print(f"No STL files found in {input_folder}")
        return
    
    print(f"Found {len(stl_files)} STL files to process")
    print(f"Decimate ratio: {decimate_ratio} (keeping {decimate_ratio*100:.1f}% of geometry)")
    
    for stl_file in stl_files:
        try:
            print(f"\nProcessing: {stl_file.name}")
            
            # Clear scene
            clear_scene()
            
            # Import STL
            obj = import_stl(stl_file)
            if obj is None:
                print(f"Failed to import {stl_file.name}")
                continue
            
            # Check mesh data
            if not obj.data or len(obj.data.vertices) == 0:
                print(f"No mesh data in {stl_file.name}")
                continue
            
            original_verts = len(obj.data.vertices)
            original_faces = len(obj.data.polygons)
            print(f"Original: {original_verts} vertices, {original_faces} faces")
            
            # Decimate mesh
            obj = decimate_mesh(obj, decimate_ratio)
            
            final_verts = len(obj.data.vertices)
            final_faces = len(obj.data.polygons)
            print(f"Decimated: {final_verts} vertices, {final_faces} faces")
            print(f"Reduction: {((original_faces - final_faces) / original_faces * 100):.1f}%")
            
            # Export STL
            output_file = Path(output_folder) / stl_file.name
            success = export_stl(obj, output_file)
            
            if success:
                print(f"Exported: {output_file.name}")
            else:
                print(f"Failed to export {stl_file.name}")
                
        except Exception as e:
            print(f"Error processing {stl_file.name}: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Main function"""
    # Parse command line arguments
    if '--' in sys.argv:
        script_args = sys.argv[sys.argv.index('--') + 1:]
    else:
        script_args = sys.argv[1:]
    
    if len(script_args) < 3:
        print("Usage: blender --background --python script.py -- input_folder output_folder ratio")
        print("Example: blender --background --python script.py -- /path/to/input /path/to/output 0.3")
        return
    
    try:
        input_folder = script_args[0]
        output_folder = script_args[1]
        decimate_ratio = float(script_args[2])
    except (ValueError, IndexError):
        print("Error: Invalid arguments")
        return
    
    if not 0 < decimate_ratio <= 1:
        print(f"Error: Ratio must be between 0 and 1, got {decimate_ratio}")
        return
    
    if not os.path.exists(input_folder):
        print(f"Error: Input folder does not exist: {input_folder}")
        return
    
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Decimate ratio: {decimate_ratio}")
    
    # Process files
    process_stl_files(input_folder, output_folder, decimate_ratio)
    print("\nProcessing complete!")

if __name__ == "__main__":
    main()
