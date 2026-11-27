// Invoke the original conditional-bias trainer with its fixed-epoch option.
#define main netflix_cli_entry
#include "../src/netflix.cpp"
#undef main
int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) != "rbm") fail("expected rbm");
        std::vector<std::string> args(argv+2,argv+argc);
        command_rbm(args,false);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
