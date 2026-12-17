"""
Hand-tuned CUDA DCP dehazing implementation.
PyCUDA DCP dehazing, used by the benchmarks and the real-time pipeline.
Allocates device buffers per call so any image size works; the buffer-reusing real-time version is
real_time_dehazing_OD/src/dcp_cuda.py.
"""
import os
import numpy as np
import cv2
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pathlib import Path


# DCP parameters
DCP_PATCH_RADIUS = 7
OMEGA = 0.95
GUIDED_FILTER_EPS = 0.0001
T0 = 0.1
GUIDED_FILTER_RADIUS = 60


def build(device="cuda"):
    """
    Build and return CUDA DCP dehazer function.
    Loads and compiles CUDA kernels, returns callable dehazer(image).
    """
    if device != "cuda":
        raise ValueError("CUDA DCP only supports GPU mode. Use dcp_pytorch for CPU.")

    # Initialize CUDA
    try:
        from pycuda import autoinit
    except:
        pass

    # Load CUDA kernels
    kernel_path = Path(__file__).resolve().parents[2] / "real_time_dehazing_OD" / "src" / "cuda_dehazing_kernels.cu"
    if not kernel_path.exists():
        raise FileNotFoundError(f"CUDA kernel file not found: {kernel_path}")

    with open(kernel_path, 'r', encoding='utf-8') as f:
        cuda_source = f.read()

    try:
        module = SourceModule(cuda_source, options=["-O3", "--maxrregcount=32", "-use_fast_math"])
    except Exception as e:
        raise RuntimeError(f"Failed to compile CUDA kernels: {e}")

    # Get kernel functions
    kernels = {
        "dark_channel_min_rgb": module.get_function("dark_channel_min_rgb_kernel"),
        "min_filter_horizontal": module.get_function("min_filter_horizontal_kernel"),
        "min_filter_vertical": module.get_function("min_filter_vertical_kernel"),
        "estimate_atmospheric_light": module.get_function("estimate_atmospheric_light_kernel"),
        "estimate_raw_transmission": module.get_function("estimate_raw_transmission_kernel"),
        "rgb_to_grayscale": module.get_function("rgb_to_grayscale_kernel"),
        "downsample2x": module.get_function("downsample2x_kernel"),
        "downsample2x": module.get_function("downsample2x_kernel"),
        "box_filter_horizontal": module.get_function("box_filter_horizontal_kernel"),
        "box_filter_vertical": module.get_function("box_filter_vertical_kernel"),
        "elementwise_square": module.get_function("elementwise_square_kernel"),
        "elementwise_multiply": module.get_function("elementwise_multiply_kernel"),
        "calc_ab": module.get_function("calc_ab_kernel"),
        "calc_refined_q": module.get_function("calc_refined_q_kernel"),
        "upsample2x": module.get_function("upsample2x_kernel"),
        "final_dehazing": module.get_function("final_dehazing_kernel"),
    }

    # Buffers are allocated per call so variable image sizes are supported (see
    # real_time_dehazing_OD/src/dcp_cuda.py for the buffer-reusing version).

    def dehaze(image_bgr):
        """
        Apply CUDA-accelerated DCP dehazing to image.

        Args:
            image_bgr: uint8 BGR image (H, W, 3)

        Returns:
            dehazed: uint8 BGR image (H, W, 3)
        """
        height, width, channels = image_bgr.shape
        num_pixels = height * width

        # Setup CUDA launch parameters
        b2d = (16, 16, 1)
        g2d = ((width + b2d[0] - 1) // b2d[0], (height + b2d[1] - 1) // b2d[1], 1)
        b1d = (256, 1, 1)
        g1d = ((num_pixels + b1d[0] - 1) // b1d[0], 1, 1)

        # Guided filter tiling parameters
        tile_w_ds = 256
        tile_h_ds = 256
        width_ds = width // 2
        height_ds = height // 2
        block_h_ds = (tile_w_ds, 1, 1)
        grid_h_ds = ((width_ds + tile_w_ds - 1) // tile_w_ds, height_ds, 1)
        block_v_ds = (1, tile_h_ds, 1)
        grid_v_ds = (width_ds, (height_ds + tile_h_ds - 1) // tile_h_ds, 1)
        shared_h_ds = (tile_w_ds + 2 * GUIDED_FILTER_RADIUS) * np.dtype(np.float32).itemsize
        shared_v_ds = (tile_h_ds + 2 * GUIDED_FILTER_RADIUS) * np.dtype(np.float32).itemsize
        g1d_ds = ((width_ds * height_ds + b1d[0] - 1) // b1d[0], 1, 1)

        # Allocate pinned CPU memory for H2D/D2H transfers
        pinned_in = cuda.pagelocked_empty(image_bgr.shape, np.uint8)
        pinned_out = cuda.pagelocked_empty(image_bgr.shape, np.uint8)

        # Allocate GPU memory
        try:
            hazy_gpu = cuda.mem_alloc(image_bgr.nbytes)
            min_rgb_gpu = cuda.mem_alloc(num_pixels * 1)  # uint8
            min_rgb_horiz_gpu = cuda.mem_alloc(num_pixels * 1)  # uint8
            dark_channel_gpu = cuda.mem_alloc(num_pixels * 1)  # uint8
            best_data_gpu = cuda.mem_alloc(8)  # 64-bit packed value
            best_data_host = np.zeros(1, dtype=np.uint64)

            raw_transmission_gpu = cuda.mem_alloc(num_pixels * 4)  # float32
            guidance_image_G_gpu = cuda.mem_alloc(num_pixels * 4)  # float32
            guidance_image_G_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            raw_transmission_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            temp_float_buffer_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32

            mean_I_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            mean_P_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            I_sq_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            mean_II_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            I_x_P_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            mean_IP_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32

            a_map_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            b_map_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            mean_a_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            mean_b_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32

            refined_transmission_ds_gpu = cuda.mem_alloc(width_ds * height_ds * 4)  # float32
            refined_transmission_gpu = cuda.mem_alloc(num_pixels * 4)  # float32
            dehazed_gpu = cuda.mem_alloc(image_bgr.nbytes)  # uint8

            stream = cuda.Stream()

            # H2D transfer
            np.copyto(pinned_in, image_bgr)
            cuda.memcpy_htod_async(hazy_gpu, pinned_in, stream)

            # 1. Dark channel: min(R,G,B) for each pixel
            kernels["dark_channel_min_rgb"](
                hazy_gpu, min_rgb_gpu,
                np.int32(width), np.int32(height), np.int32(channels),
                block=b2d, grid=g2d, stream=stream
            )

            # 2. Min filter: horizontal then vertical for dark channel
            kernels["min_filter_horizontal"](
                min_rgb_gpu, min_rgb_horiz_gpu,
                np.int32(width), np.int32(height), np.int32(DCP_PATCH_RADIUS),
                block=b2d, grid=g2d, stream=stream
            )
            kernels["min_filter_vertical"](
                min_rgb_horiz_gpu, dark_channel_gpu,
                np.int32(width), np.int32(height), np.int32(DCP_PATCH_RADIUS),
                block=b2d, grid=g2d, stream=stream
            )

            # 3. Estimate atmospheric light on GPU
            kernels["estimate_atmospheric_light"](
                dark_channel_gpu, hazy_gpu, best_data_gpu,
                np.int32(width), np.int32(height),
                block=b1d, grid=g1d, stream=stream
            )
            stream.synchronize()
            cuda.memcpy_dtoh(best_data_host, best_data_gpu)

            # Extract atmospheric light (packed as: R(8) | G(8) | B(8) | idx(32))
            val = int(best_data_host[0])
            R = (val >> 48) & 0xff
            G = (val >> 40) & 0xff
            B = (val >> 32) & 0xff
            A_r, A_g, A_b = float(R), float(G), float(B)

            # 4. Estimate raw transmission
            kernels["estimate_raw_transmission"](
                dark_channel_gpu, raw_transmission_gpu,
                np.float32(A_r), np.float32(A_g), np.float32(A_b), np.float32(OMEGA),
                np.int32(width), np.int32(height),
                block=b2d, grid=g2d, stream=stream
            )

            # 5. RGB to grayscale for guidance
            kernels["rgb_to_grayscale"](
                hazy_gpu, guidance_image_G_gpu,
                np.int32(width), np.int32(height), np.int32(channels),
                block=b2d, grid=g2d, stream=stream
            )

            # 6. Downsample 2x for fast guided filter
            b2d_ds = (16, 16, 1)
            g2d_ds = ((width // 2 + b2d_ds[0] - 1) // b2d_ds[0],
                     (height // 2 + b2d_ds[1] - 1) // b2d_ds[1], 1)
            kernels["downsample2x"](
                guidance_image_G_gpu, guidance_image_G_ds_gpu,
                np.int32(width), np.int32(height),
                block=b2d_ds, grid=g2d_ds, stream=stream
            )
            kernels["downsample2x"](
                raw_transmission_gpu, raw_transmission_ds_gpu,
                np.int32(width), np.int32(height),
                block=b2d_ds, grid=g2d_ds, stream=stream
            )

            # 7. Guided filter: compute mean_I
            kernels["box_filter_horizontal"](
                guidance_image_G_ds_gpu, temp_float_buffer_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_h_ds, grid=grid_h_ds, shared=shared_h_ds, stream=stream
            )
            kernels["box_filter_vertical"](
                temp_float_buffer_ds_gpu, mean_I_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_v_ds, grid=grid_v_ds, shared=shared_v_ds, stream=stream
            )

            # 8. Guided filter: compute mean_P
            kernels["box_filter_horizontal"](
                raw_transmission_ds_gpu, temp_float_buffer_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_h_ds, grid=grid_h_ds, shared=shared_h_ds, stream=stream
            )
            kernels["box_filter_vertical"](
                temp_float_buffer_ds_gpu, mean_P_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_v_ds, grid=grid_v_ds, shared=shared_v_ds, stream=stream
            )

            # 9. Compute mean_II and mean_IP
            kernels["elementwise_square"](
                guidance_image_G_ds_gpu, I_sq_ds_gpu, np.int32(width_ds * height_ds),
                block=b1d, grid=g1d_ds, stream=stream
            )
            kernels["box_filter_horizontal"](
                I_sq_ds_gpu, temp_float_buffer_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_h_ds, grid=grid_h_ds, shared=shared_h_ds, stream=stream
            )
            kernels["box_filter_vertical"](
                temp_float_buffer_ds_gpu, mean_II_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_v_ds, grid=grid_v_ds, shared=shared_v_ds, stream=stream
            )

            kernels["elementwise_multiply"](
                guidance_image_G_ds_gpu, raw_transmission_ds_gpu, I_x_P_ds_gpu,
                np.int32(width_ds * height_ds),
                block=b1d, grid=g1d_ds, stream=stream
            )
            kernels["box_filter_horizontal"](
                I_x_P_ds_gpu, temp_float_buffer_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_h_ds, grid=grid_h_ds, shared=shared_h_ds, stream=stream
            )
            kernels["box_filter_vertical"](
                temp_float_buffer_ds_gpu, mean_IP_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_v_ds, grid=grid_v_ds, shared=shared_v_ds, stream=stream
            )

            # 10. Compute a and b coefficients
            kernels["calc_ab"](
                mean_I_ds_gpu, mean_P_ds_gpu, mean_II_ds_gpu, mean_IP_ds_gpu,
                np.float32(GUIDED_FILTER_EPS),
                a_map_ds_gpu, b_map_ds_gpu, np.int32(width_ds * height_ds),
                block=b1d, grid=g1d_ds, stream=stream
            )

            # 11. Compute mean_a and mean_b
            kernels["box_filter_horizontal"](
                a_map_ds_gpu, temp_float_buffer_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_h_ds, grid=grid_h_ds, shared=shared_h_ds, stream=stream
            )
            kernels["box_filter_vertical"](
                temp_float_buffer_ds_gpu, mean_a_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_v_ds, grid=grid_v_ds, shared=shared_v_ds, stream=stream
            )

            kernels["box_filter_horizontal"](
                b_map_ds_gpu, temp_float_buffer_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_h_ds, grid=grid_h_ds, shared=shared_h_ds, stream=stream
            )
            kernels["box_filter_vertical"](
                temp_float_buffer_ds_gpu, mean_b_ds_gpu,
                np.int32(width_ds), np.int32(height_ds), np.int32(GUIDED_FILTER_RADIUS),
                block=block_v_ds, grid=grid_v_ds, shared=shared_v_ds, stream=stream
            )

            # 12. Refine transmission map
            kernels["calc_refined_q"](
                mean_a_ds_gpu, mean_b_ds_gpu, guidance_image_G_ds_gpu, refined_transmission_ds_gpu,
                np.int32(width_ds * height_ds),
                block=b1d, grid=g1d_ds, stream=stream
            )

            # 13. Upsample refined transmission
            kernels["upsample2x"](
                refined_transmission_ds_gpu, refined_transmission_gpu,
                np.int32(width), np.int32(height),
                block=b2d, grid=g2d, stream=stream
            )

            # 14. Final dehazing: J = (I - A) / max(t, T0) + A
            kernels["final_dehazing"](
                hazy_gpu, refined_transmission_gpu,
                np.float32(A_r), np.float32(A_g), np.float32(A_b), np.float32(T0),
                dehazed_gpu,
                np.int32(width), np.int32(height), np.int32(channels),
                block=b2d, grid=g2d, stream=stream
            )

            stream.synchronize()

            # D2H transfer
            cuda.memcpy_dtoh(pinned_out, dehazed_gpu)
            result = pinned_out.copy()

            # Free GPU memory
            hazy_gpu.free()
            min_rgb_gpu.free()
            min_rgb_horiz_gpu.free()
            dark_channel_gpu.free()
            best_data_gpu.free()
            raw_transmission_gpu.free()
            guidance_image_G_gpu.free()
            guidance_image_G_ds_gpu.free()
            raw_transmission_ds_gpu.free()
            temp_float_buffer_ds_gpu.free()
            mean_I_ds_gpu.free()
            mean_P_ds_gpu.free()
            I_sq_ds_gpu.free()
            mean_II_ds_gpu.free()
            I_x_P_ds_gpu.free()
            mean_IP_ds_gpu.free()
            a_map_ds_gpu.free()
            b_map_ds_gpu.free()
            mean_a_ds_gpu.free()
            mean_b_ds_gpu.free()
            refined_transmission_ds_gpu.free()
            refined_transmission_gpu.free()
            dehazed_gpu.free()

            return result

        except cuda.Error as e:
            raise RuntimeError(f"CUDA error during dehazing: {e}")

    return dehaze
