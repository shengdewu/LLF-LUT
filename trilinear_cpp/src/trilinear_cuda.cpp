#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "trilinear_kernel.h"

int trilinear_forward_cuda(torch::Tensor lut, torch::Tensor image, torch::Tensor output,
                           int lut_dim, int shift, float binsize, int width, int height, int batch)
{
//    TORCH_CHECK(image.is_cuda(), "image must be a CUDA tensor");
//    TORCH_CHECK(image_grad.is_cuda(), "image_grad must be a CUDA tensor");
//    TORCH_CHECK(lut_grad.is_cuda(), "lut_grad must be a CUDA tensor");
//    TORCH_CHECK(image.dtype() == torch::kFloat32, "image must be float32");
//    TORCH_CHECK(image_grad.dtype() == torch::kFloat32, "image_grad must be float32");
//    TORCH_CHECK(lut_grad.dtype() == torch::kFloat32, "lut_grad must be float32");

    // Grab the input tensor
    float * lut_flat = lut.data_ptr<float>();
    float * image_flat = image.data_ptr<float>();
    float * output_flat = output.data_ptr<float>();

    TriLinearForwardLaucher(lut_flat, image_flat, output_flat, lut_dim, shift, binsize, width, height, batch,
                            c10::cuda::getCurrentCUDAStream(image.get_device()));

    return 1;
}

int trilinear_backward_cuda(torch::Tensor image, torch::Tensor image_grad, torch::Tensor lut_grad,
                            int lut_dim, int shift, float binsize, int width, int height, int batch)
{
//    TORCH_CHECK(image.is_cuda(), "image must be a CUDA tensor");
//    TORCH_CHECK(image_grad.is_cuda(), "image_grad must be a CUDA tensor");
//    TORCH_CHECK(lut_grad.is_cuda(), "lut_grad must be a CUDA tensor");
//    TORCH_CHECK(image.dtype() == torch::kFloat32, "image must be float32");
//    TORCH_CHECK(image_grad.dtype() == torch::kFloat32, "image_grad must be float32");
//    TORCH_CHECK(lut_grad.dtype() == torch::kFloat32, "lut_grad must be float32");

    // Grab the input tensor
    float * image_grad_flat = image_grad.data_ptr<float>();
    float * image_flat = image.data_ptr<float>();
    float * lut_grad_flat = lut_grad.data_ptr<float>();

    TriLinearBackwardLaucher(image_flat, image_grad_flat, lut_grad_flat, lut_dim, shift, binsize, width, height, batch,
                             c10::cuda::getCurrentCUDAStream(image.get_device()));

    return 1;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &trilinear_forward_cuda, "Trilinear forward");
  m.def("backward", &trilinear_backward_cuda, "Trilinear backward");
}

