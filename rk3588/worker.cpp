#include "RK35llm.h"
#include <unistd.h>
#include <stdexcept>
static std::string decode(const std::string& s) {
    if (s.size()%2) throw std::runtime_error("invalid input");
    std::string out;
    for (size_t i=0;i<s.size();i+=2) out.push_back(static_cast<char>(std::stoul(s.substr(i,2),nullptr,16)));
    return out;
}
static std::string encode(const std::string& s) {
    static const char* h="0123456789abcdef"; std::string out;
    for (unsigned char c:s) { out+=h[c>>4]; out+=h[c&15]; } return out;
}
int main(int argc,char** argv) {
    if(argc!=5) return 2;
    // Keep native runtime diagnostics away from the response protocol.
    int protocol=dup(STDOUT_FILENO); dup2(STDERR_FILENO,STDOUT_FILENO);
    FILE* replies=fdopen(protocol,"w");
    RK35llm llm; llm.SetInfo(false); llm.SetSilence(true); llm.SetThinking(false);
    if(!llm.LoadModel(argv[1],argv[2],std::stoi(argv[3]),std::stoi(argv[4]))) return 3;
    fprintf(replies,"READY\n"); fflush(replies);
    std::string line;
    while(std::getline(std::cin,line)) {
        try {
            std::string prompt=decode(line);
            // This integration serves text only; never invoke an unloaded image encoder input.
            if(prompt.find("<image>")!=std::string::npos || prompt.find("<video>")!=std::string::npos) throw std::runtime_error("image input disabled");
            llm.Ask("clear");
            auto answer=llm.Ask(prompt);
            if(answer.empty() || answer.find("[Error during inference]")!=std::string::npos) throw std::runtime_error("inference failed");
            fprintf(replies,"OK %s\n",encode(answer).c_str());
        } catch (...) { fprintf(replies,"ERROR\n"); }
        fflush(replies);
    }
    fclose(replies);
}
