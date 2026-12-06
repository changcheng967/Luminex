#pragma once

// =====================================================================================================================
// The opening book
// =====================================================================================================================

#include <cstdint>
#include <string>

namespace luminex {

class Position;

// Polyglot opening book reader
class Book {
public:
    // The book at path; false, with no book open, when it cannot be read as one
    bool open(const char* path);
    void close();

    // Probe book for current position. Returns UCI move string or empty.
    std::string probe(const Position& pos);

    bool is_open() const { return file_ != nullptr; }

private:
    struct Entry {
        uint64_t key;
        uint16_t move;
        uint16_t weight;
        uint32_t learn;
    };

    // Entries are counted and placed in 64 bits: a book past 2 GB has more
    // than 2^27 of them, past a 32-bit byte offset
    Entry read_entry(int64_t index);
    int64_t find_pos(uint64_t key);

    FILE* file_ = nullptr;
    int64_t size_ = 0;
};

// Global book instance
extern Book g_book;
extern std::string g_book_path;

// Compute Polyglot hash for a position
uint64_t compute_polyglot_key(const Position& pos);

} // namespace luminex
