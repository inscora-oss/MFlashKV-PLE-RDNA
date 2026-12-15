#pragma once
#include "mflashkv/hip.hpp"
#include <hip/hip_runtime.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace example {
using namespace mflashkv;
namespace io = mflashkv::hip;

inline void check(int rc, const char* call) {
    if (rc)
        throw std::runtime_error(std::string(call) + ": " + std::strerror(-rc));
}
inline void check(hipError_t rc) {
    if (rc != hipSuccess)
        throw std::runtime_error(hipGetErrorString(rc));
}
inline void save(const std::string& path, const void* data, size_t size) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), size);
    file.close();
    if (!file)
        throw std::runtime_error("Cannot write " + path);
}

struct Session {
    // Only page is registered with the NIC in RoCE mode. The kernels read their metadata from device.
    struct Input {
        IoRequest request;
        uint32_t count;
        IoStatus result;
        IoBatch batch;
    };
    Input input{};
    Input* device = nullptr;
    uint8_t* page = nullptr;
    io::IoContext* context = nullptr;
    io::IoLink link;
    io::IoBuffer buffer;
    hipStream_t stream = nullptr;

    template <class T> static T number(const char* text) {
        const char* end = text + std::strlen(text);
        T value;
        const auto parsed = std::from_chars(text, end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::runtime_error(std::string("Invalid decimal number: ") + text);
        return value;
    }

#ifndef MFLASHKV_HIP_LOCAL_ONLY
    void open_roce(char** argv) {
        const std::string dir = argv[1];
        io::ContextOptions options;
        options.gpu = std::stoi(argv[2]);
        options.hca = argv[3];
        check(io::create_context(options, &context), "create_context");

        io::LinkOptions remote;
        std::ifstream target(dir + "/target.bin", std::ios::binary);
        if (!target.read(reinterpret_cast<char*>(&remote.endpoint), sizeof(remote.endpoint)))
            throw std::runtime_error("Cannot read " + dir + "/target.bin");
        mflashkv_endpoint peer{};
        check(io::prepare_link(context, remote, &link, &peer), "prepare_link");
        save(dir + "/peer.bin", &peer, sizeof(peer));
        std::fprintf(stderr, "Connect peer.bin on the target, then press Enter.\n");
        if (std::getchar() == EOF)
            throw std::runtime_error("Missing target connection acknowledgement");
        check(io::activate_link(&link), "activate_link");

        check(hipMalloc(&page, kBlockBytes));
        check(io::register_buffer(context, page, kBlockBytes, &buffer), "register_buffer");
    }
#endif

    // Local: --local GPU INDEX QID BLOCK_ID [FILE]
    // RoCE:  RUN_DIRECTORY GPU HCA BLOCK_ID [INPUT_FILE]
    void open(char** argv) {
        const bool local = std::strcmp(argv[1], "--local") == 0;
        const uint64_t block_id = number<uint64_t>(local ? argv[5] : argv[4]);
        if (local) {
            io::LocalLinkOptions options;
            options.gpu = number<int>(argv[2]);
            options.index = number<uint32_t>(argv[3]);
            options.qid = number<uint32_t>(argv[4]);
            check(io::open_local_link(options, &link), "open_local_link");
            check(hipMalloc(&page, kBlockBytes));
        } else {
#ifdef MFLASHKV_HIP_LOCAL_ONLY
            throw std::runtime_error("Use --local with the local-only build");
#else
            open_roce(argv);
#endif
        }
        check(hipMalloc(&device, sizeof(Input)));
        input.request = {block_id, page, buffer.view.lkey};
        input.count = 1;
        input.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        check(hipMemcpyAsync(device, &input, sizeof(input), hipMemcpyHostToDevice, stream));
    }

    void run(Operation op) {
        int rc = io::submit_batches(&device->batch, 1, stream, op);
        if (!rc)
            rc = io::finish_batches(&device->batch, 1, stream);
        check(rc, "submit/finish");
        check(hipMemcpyAsync(&input.result, &device->result, sizeof(IoStatus), hipMemcpyDeviceToHost,
                             stream));
        check(hipStreamSynchronize(stream));
        if (input.result.code != IoCode::Success)
            throw std::runtime_error("I/O failed, IoCode=" + std::to_string(unsigned(input.result.code)));
    }

    int close(int exit_code) {
        int rc;
#ifndef MFLASHKV_HIP_LOCAL_ONLY
        if (context)
            rc = io::close_context(&context);
        else
#endif
            rc = io::close_link(&link);
        if (rc) {
            std::fprintf(stderr, "close: %s\n", std::strerror(-rc));
            return 1;
        }
        if (stream && hipStreamDestroy(stream) != hipSuccess)
            exit_code = 1;
        if (device && hipFree(device) != hipSuccess)
            exit_code = 1;
        if (page && hipFree(page) != hipSuccess)
            exit_code = 1;
        return exit_code;
    }
};
} // namespace example
