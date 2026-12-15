#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    const bool local = argc > 1 && std::strcmp(argv[1], "--local") == 0;
    if (argc != (local ? 7 : 6)) {
        std::fprintf(stderr,
                     "Usage: write RUN_DIRECTORY GPU HCA BLOCK_ID INPUT_FILE\n"
                     "       write --local GPU INDEX QID BLOCK_ID INPUT_FILE\n");
        return 2;
    }
    example::Session session;
    uint8_t block[kBlockBytes];
    int exit_code = 0;
    try {
        const char* input_path = local ? argv[6] : argv[5];
        std::ifstream source(input_path, std::ios::binary);
        if (!source)
            throw std::runtime_error(std::string("Cannot open ") + input_path);
        if (!source.read(reinterpret_cast<char*>(block), sizeof(block)) || source.peek() != EOF ||
            source.bad())
            throw std::runtime_error("INPUT_FILE must contain exactly 4096 bytes");

        session.open(argv);
        example::check(
            hipMemcpyAsync(session.page, block, sizeof(block), hipMemcpyHostToDevice, session.stream));
        session.run(Operation::Write);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}
