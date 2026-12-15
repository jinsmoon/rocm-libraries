/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/PrefetchMovePass.hpp"

#include <iostream>
#include <iterator>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/RegisterKey.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

#define DEBUG_TYPE "PrefetchMovePass"

namespace {
using namespace stinkytofu;

bool isGl2Prefetch(const StinkyInstruction& inst) {
    return isGlobalPrefetch(inst) || isFLATPrefetch(inst);
}

StinkyInstruction* asInst(BasicBlock::iterator it) {
    return dyn_cast<StinkyInstruction>(it.getNodePtr());
}

// A prefetch may pass `cand` when cand does not write the prefetch's address, is not control
// flow, and is not a wait on a counter other than the LDS-read and tensor counters (a prefetch
// bumps neither).
bool canPass(const StinkyInstruction& cand, const RegKeySet& address) {
    if (isBranch(cand) || isCall(cand)) return false;
    if (hasDestSourceOverlap(cand, address)) return false;
    if (isWaitCnt(cand)) {
        const auto op = cand.getUnifiedOpcode();
        return op == GFX::s_wait_dscnt || op == GFX::s_wait_tensorcnt;
    }
    return true;
}

// Returns the iterator the prefetch must be inserted in front of, or pfIt when it stays.
BasicBlock::iterator destination(BasicBlock& bb, BasicBlock::iterator pfIt, int mode) {
    RegKeySet address;
    addSources(address, getStinkyInst(pfIt));

    BasicBlock::iterator dest = pfIt;
    for (BasicBlock::iterator it = std::next(pfIt); it != bb.end(); ++it) {
        StinkyInstruction* cand = asInst(it);
        if (!cand) break;
        if (mode == 1) {
            // Only over ds_loads, and over the prefetches of the same group already moved.
            if (isDSRead(*cand) && canPass(*cand, address)) {
                dest = std::next(it);
                continue;
            }
            if (isGl2Prefetch(*cand)) continue;
            break;
        }
        if (isTensorLoad(*cand)) {
            if (mode == 3) dest = it;
            return dest;
        }
        if (!canPass(*cand, address)) return pfIt;
        if (mode == 2 && (isMatrixInstruction(*cand) || isDSRead(*cand))) dest = std::next(it);
    }
    // Modes 2 and 3 need a tensor_load in the block.
    return mode == 1 ? dest : pfIt;
}

size_t movePrefetchesInBlock(BasicBlock& bb, int mode) {
    std::vector<BasicBlock::iterator> prefetches;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        StinkyInstruction* inst = asInst(it);
        if (inst && isGl2Prefetch(*inst)) prefetches.push_back(it);
    }
    size_t moved = 0;
    // Mode 1 goes bottom-up and modes 2 and 3 top-down, so a group keeps its order.
    for (size_t k = 0; k < prefetches.size(); ++k) {
        BasicBlock::iterator pfIt = prefetches[mode == 1 ? prefetches.size() - 1 - k : k];
        BasicBlock::iterator dest = destination(bb, pfIt, mode);
        if (dest == pfIt || dest == std::next(pfIt)) continue;
        if (mode != 1) {
            // Land behind the prefetches of the group that already moved here.
            while (dest != bb.end() && asInst(dest) && isGl2Prefetch(*asInst(dest)) &&
                   dest != pfIt)
                ++dest;
            if (dest == pfIt || dest == std::next(pfIt)) continue;
        }
        IRBase* node = pfIt.getNodePtr();
        bb.removeIR(node);
        bb.insertIR(dest, node);
        ++moved;
    }
    return moved;
}

class PrefetchMovePassImpl : public StinkyInstPass {
   public:
    PrefetchMovePassImpl(int mode, std::vector<Function*> functions)
        : mode_(mode), functions_(std::move(functions)) {}

    static char ID;

    const char* getName() const override {
        return "PrefetchMovePass";
    }

    PassID getPassID() const override {
        return &PrefetchMovePassImpl::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        size_t moved = 0;
        if (!functions_.empty()) {
            for (Function* f : functions_)
                if (f) moved += processFunction(*f, passCtx);
        } else {
            moved = processFunction(func, passCtx);
        }
        PASS_DEBUG(std::cerr << "[PrefetchMovePass] mode=" << mode_ << " moved=" << moved << "\n");
        return preserveCFGAnalyses();
    }

   private:
    size_t processFunction(Function& func, PassContext& passCtx) const {
        size_t moved = 0;
        for (BasicBlock& bb : func) {
            if (!passCtx.shouldProcessBasicBlock(bb)) continue;
            moved += movePrefetchesInBlock(bb, mode_);
        }
        return moved;
    }

    int mode_;
    std::vector<Function*> functions_;
};

char PrefetchMovePassImpl::ID = 0;

}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createPrefetchMovePass(int mode, std::vector<Function*> functions) {
    if (mode < 1 || mode > 3) return nullptr;
    return std::make_unique<PrefetchMovePassImpl>(mode, std::move(functions));
}
}  // namespace stinkytofu
