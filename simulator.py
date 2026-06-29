"""
RISC-V 32-bit ISA Simulator
Based on Harris & Harris "Digital Design and Computer Architecture: RISC-V Edition"

Supports: LB, LH, LW, LBU, LHU, ADDI, SLLI, SLTI, SLTIU, XORI, SRLI, SRAI,
          ORI, ANDI, AUIPC, SB, SH, SW, ADD, SUB, SLL, SLT, SLTU, XOR, SRL,
          SRA, OR, AND, LUI, BEQ, BNE, BLT, BGE, BLTU, BGEU, JALR, JAL
"""

from typing import Optional

MEMORY_SIZE = 0x10000  # 64 KB

# RISC-V opcode map (bits 6:0)
OPC_LOAD    = 0b0000011
OPC_STORE   = 0b0100011
OPC_BRANCH  = 0b1100011
OPC_JALR    = 0b1100111
OPC_JAL     = 0b1101111
OPC_LUI     = 0b0110111
OPC_AUIPC   = 0b0010111
OPC_IMM     = 0b0010011  # I-type ALU (addi, etc.)
OPC_REG     = 0b0110011  # R-type ALU (add, sub, etc.)

# ABI register names
REG_NAMES = [
    "zero", "ra", "sp",  "gp",  "tp",  "t0",  "t1",  "t2",
    "s0",   "s1", "a0",  "a1",  "a2",  "a3",  "a4",  "a5",
    "a6",   "a7", "s2",  "s3",  "s4",  "s5",  "s6",  "s7",
    "s8",   "s9", "s10", "s11", "t3",  "t4",  "t5",  "t6",
]


def sign_extend(value: int, bits: int) -> int:
    """Sign-extend a value from 'bits' width to Python int (32-bit semantics)."""
    sign_bit = 1 << (bits - 1)
    return (value & (sign_bit - 1)) - (value & sign_bit)


def to_u32(value: int) -> int:
    """Wrap to unsigned 32-bit."""
    return value & 0xFFFFFFFF


def to_s32(value: int) -> int:
    """Interpret a 32-bit pattern as signed."""
    value = to_u32(value)
    if value >= 0x80000000:
        return value - 0x100000000
    return value


class RISCVSimulator:
    def __init__(self):
        self.memory: bytearray = bytearray(MEMORY_SIZE)
        self.regs: list[int] = [0] * 32   # x0..x31, unsigned 32-bit stored
        self.pc: int = 0
        self.halted: bool = False
        self.loaded: bool = False
        self.last_instruction: str = ""
        self.last_error: str = ""
        self.step_count: int = 0

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    def load(self, data: bytes) -> None:
        """Load raw binary into memory starting at address 0x00000000."""
        self.memory = bytearray(MEMORY_SIZE)
        self.regs = [0] * 32
        self.pc = 0
        self.halted = False
        self.last_instruction = ""
        self.last_error = ""
        self.step_count = 0
        self.loaded = True

        if len(data) > MEMORY_SIZE:
            data = data[:MEMORY_SIZE]
        self.memory[:len(data)] = data

    # ------------------------------------------------------------------
    # Memory access (little-endian)
    # ------------------------------------------------------------------
    def _mem_read_byte(self, addr: int) -> int:
        addr = to_u32(addr)
        if addr >= MEMORY_SIZE:
            raise MemoryError(f"Read out of bounds: 0x{addr:08X}")
        return self.memory[addr]

    def _mem_read_half(self, addr: int) -> int:
        b0 = self._mem_read_byte(addr)
        b1 = self._mem_read_byte(addr + 1)
        return b0 | (b1 << 8)

    def _mem_read_word(self, addr: int) -> int:
        b0 = self._mem_read_byte(addr)
        b1 = self._mem_read_byte(addr + 1)
        b2 = self._mem_read_byte(addr + 2)
        b3 = self._mem_read_byte(addr + 3)
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    def _mem_write_byte(self, addr: int, value: int) -> None:
        addr = to_u32(addr)
        if addr >= MEMORY_SIZE:
            raise MemoryError(f"Write out of bounds: 0x{addr:08X}")
        self.memory[addr] = value & 0xFF

    def _mem_write_half(self, addr: int, value: int) -> None:
        self._mem_write_byte(addr,     value & 0xFF)
        self._mem_write_byte(addr + 1, (value >> 8) & 0xFF)

    def _mem_write_word(self, addr: int, value: int) -> None:
        self._mem_write_byte(addr,     value & 0xFF)
        self._mem_write_byte(addr + 1, (value >> 8)  & 0xFF)
        self._mem_write_byte(addr + 2, (value >> 16) & 0xFF)
        self._mem_write_byte(addr + 3, (value >> 24) & 0xFF)

    # ------------------------------------------------------------------
    # Register helpers (x0 always 0)
    # ------------------------------------------------------------------
    def _reg_read(self, idx: int) -> int:
        if idx == 0:
            return 0
        return to_u32(self.regs[idx])

    def _reg_write(self, idx: int, value: int) -> None:
        if idx == 0:
            return  # x0 is hardwired to 0
        self.regs[idx] = to_u32(value)

    # ------------------------------------------------------------------
    # Decode helpers (Harris & Harris field extraction)
    # ------------------------------------------------------------------
    @staticmethod
    def _opcode(instr: int) -> int:  return instr & 0x7F
    @staticmethod
    def _rd(instr: int) -> int:      return (instr >> 7)  & 0x1F
    @staticmethod
    def _funct3(instr: int) -> int:  return (instr >> 12) & 0x7
    @staticmethod
    def _rs1(instr: int) -> int:     return (instr >> 15) & 0x1F
    @staticmethod
    def _rs2(instr: int) -> int:     return (instr >> 20) & 0x1F
    @staticmethod
    def _funct7(instr: int) -> int:  return (instr >> 25) & 0x7F

    @staticmethod
    def _imm_i(instr: int) -> int:
        """I-type immediate [11:0] sign-extended."""
        raw = (instr >> 20) & 0xFFF
        return sign_extend(raw, 12)

    @staticmethod
    def _imm_s(instr: int) -> int:
        """S-type immediate sign-extended."""
        raw = (((instr >> 25) & 0x7F) << 5) | ((instr >> 7) & 0x1F)
        return sign_extend(raw, 12)

    @staticmethod
    def _imm_b(instr: int) -> int:
        """B-type immediate sign-extended (branch offset)."""
        bit12  = (instr >> 31) & 1
        bit11  = (instr >> 7)  & 1
        bits10_5 = (instr >> 25) & 0x3F
        bits4_1  = (instr >> 8)  & 0xF
        raw = (bit12 << 12) | (bit11 << 11) | (bits10_5 << 5) | (bits4_1 << 1)
        return sign_extend(raw, 13)

    @staticmethod
    def _imm_u(instr: int) -> int:
        """U-type immediate (upper 20 bits, already shifted)."""
        return instr & 0xFFFFF000  # bits [31:12] in place

    @staticmethod
    def _imm_j(instr: int) -> int:
        """J-type immediate sign-extended (JAL offset)."""
        bit20    = (instr >> 31) & 1
        bits10_1 = (instr >> 21) & 0x3FF
        bit11    = (instr >> 20) & 1
        bits19_12= (instr >> 12) & 0xFF
        raw = (bit20 << 20) | (bits19_12 << 12) | (bit11 << 11) | (bits10_1 << 1)
        return sign_extend(raw, 21)

    # ------------------------------------------------------------------
    # Step: fetch → decode → execute
    # ------------------------------------------------------------------
    def step(self) -> dict:
        """Execute one instruction. Returns info dict."""
        if not self.loaded:
            return {"ok": False, "error": "No program loaded"}
        if self.halted:
            return {"ok": False, "error": "CPU is halted"}

        pc_before = self.pc
        self.last_error = ""

        # Snapshot registers BEFORE execution so we can compute a diff
        regs_before = list(self.regs)

        # --- FETCH ---
        try:
            instr = self._mem_read_word(self.pc)
        except MemoryError as e:
            self.halted = True
            self.last_error = str(e)
            return {"ok": False, "error": self.last_error}

        opcode  = self._opcode(instr)
        rd      = self._rd(instr)
        funct3  = self._funct3(instr)
        rs1_idx = self._rs1(instr)
        rs2_idx = self._rs2(instr)
        funct7  = self._funct7(instr)

        rs1_val = self._reg_read(rs1_idx)
        rs2_val = self._reg_read(rs2_idx)

        # Default: advance PC by 4
        next_pc = self.pc + 4
        instr_str = f"0x{instr:08X}"

        try:
            # ---- LOAD (I-type) ----
            if opcode == OPC_LOAD:
                imm  = self._imm_i(instr)
                addr = to_u32(rs1_val + imm)
                if funct3 == 0b000:   # LB
                    val = sign_extend(self._mem_read_byte(addr), 8)
                    instr_str = f"lb x{rd}, {imm}(x{rs1_idx})"
                elif funct3 == 0b001: # LH
                    val = sign_extend(self._mem_read_half(addr), 16)
                    instr_str = f"lh x{rd}, {imm}(x{rs1_idx})"
                elif funct3 == 0b010: # LW
                    val = self._mem_read_word(addr)
                    instr_str = f"lw x{rd}, {imm}(x{rs1_idx})"
                elif funct3 == 0b100: # LBU
                    val = self._mem_read_byte(addr)
                    instr_str = f"lbu x{rd}, {imm}(x{rs1_idx})"
                elif funct3 == 0b101: # LHU
                    val = self._mem_read_half(addr)
                    instr_str = f"lhu x{rd}, {imm}(x{rs1_idx})"
                else:
                    raise ValueError(f"Unknown LOAD funct3=0b{funct3:03b}")
                self._reg_write(rd, val)

            # ---- STORE (S-type) ----
            elif opcode == OPC_STORE:
                imm  = self._imm_s(instr)
                addr = to_u32(rs1_val + imm)
                if funct3 == 0b000:   # SB
                    self._mem_write_byte(addr, rs2_val)
                    instr_str = f"sb x{rs2_idx}, {imm}(x{rs1_idx})"
                elif funct3 == 0b001: # SH
                    self._mem_write_half(addr, rs2_val)
                    instr_str = f"sh x{rs2_idx}, {imm}(x{rs1_idx})"
                elif funct3 == 0b010: # SW
                    self._mem_write_word(addr, rs2_val)
                    instr_str = f"sw x{rs2_idx}, {imm}(x{rs1_idx})"
                else:
                    raise ValueError(f"Unknown STORE funct3=0b{funct3:03b}")

            # ---- BRANCH (B-type) ----
            elif opcode == OPC_BRANCH:
                imm = self._imm_b(instr)
                taken = False
                if funct3 == 0b000:   # BEQ
                    taken = (rs1_val == rs2_val)
                    instr_str = f"beq x{rs1_idx}, x{rs2_idx}, {imm}"
                elif funct3 == 0b001: # BNE
                    taken = (rs1_val != rs2_val)
                    instr_str = f"bne x{rs1_idx}, x{rs2_idx}, {imm}"
                elif funct3 == 0b100: # BLT (signed)
                    taken = (to_s32(rs1_val) < to_s32(rs2_val))
                    instr_str = f"blt x{rs1_idx}, x{rs2_idx}, {imm}"
                elif funct3 == 0b101: # BGE (signed)
                    taken = (to_s32(rs1_val) >= to_s32(rs2_val))
                    instr_str = f"bge x{rs1_idx}, x{rs2_idx}, {imm}"
                elif funct3 == 0b110: # BLTU (unsigned)
                    taken = (rs1_val < rs2_val)
                    instr_str = f"bltu x{rs1_idx}, x{rs2_idx}, {imm}"
                elif funct3 == 0b111: # BGEU (unsigned)
                    taken = (rs1_val >= rs2_val)
                    instr_str = f"bgeu x{rs1_idx}, x{rs2_idx}, {imm}"
                else:
                    raise ValueError(f"Unknown BRANCH funct3=0b{funct3:03b}")
                if taken:
                    next_pc = to_u32(self.pc + imm)

            # ---- JALR (I-type) ----
            elif opcode == OPC_JALR:
                imm     = self._imm_i(instr)
                target  = to_u32((rs1_val + imm) & ~1)
                link    = next_pc
                self._reg_write(rd, link)
                next_pc = target
                instr_str = f"jalr x{rd}, x{rs1_idx}, {imm}"

            # ---- JAL (J-type) ----
            elif opcode == OPC_JAL:
                imm    = self._imm_j(instr)
                link   = next_pc
                self._reg_write(rd, link)
                next_pc = to_u32(self.pc + imm)
                instr_str = f"jal x{rd}, {imm}"

            # ---- LUI (U-type) ----
            elif opcode == OPC_LUI:
                val = self._imm_u(instr)
                self._reg_write(rd, val)
                instr_str = f"lui x{rd}, 0x{(val >> 12) & 0xFFFFF:05X}"

            # ---- AUIPC (U-type) ----
            elif opcode == OPC_AUIPC:
                val = to_u32(self.pc + self._imm_u(instr))
                self._reg_write(rd, val)
                imm_u = self._imm_u(instr)
                instr_str = f"auipc x{rd}, 0x{(imm_u >> 12) & 0xFFFFF:05X}"

            # ---- I-type ALU ----
            elif opcode == OPC_IMM:
                imm   = self._imm_i(instr)
                shamt = rs2_idx  # bits [24:20] of imm field used as shamt
                if funct3 == 0b000:   # ADDI
                    val = to_s32(rs1_val) + imm
                    instr_str = f"addi x{rd}, x{rs1_idx}, {imm}"
                elif funct3 == 0b001: # SLLI
                    val = rs1_val << (shamt & 0x1F)
                    instr_str = f"slli x{rd}, x{rs1_idx}, {shamt & 0x1F}"
                elif funct3 == 0b010: # SLTI (signed)
                    val = 1 if to_s32(rs1_val) < imm else 0
                    instr_str = f"slti x{rd}, x{rs1_idx}, {imm}"
                elif funct3 == 0b011: # SLTIU (unsigned, imm sign-extended then compared unsigned)
                    val = 1 if rs1_val < to_u32(imm) else 0
                    instr_str = f"sltiu x{rd}, x{rs1_idx}, {imm}"
                elif funct3 == 0b100: # XORI
                    val = rs1_val ^ to_u32(imm)
                    instr_str = f"xori x{rd}, x{rs1_idx}, {imm}"
                elif funct3 == 0b101:
                    if funct7 == 0b0000000:   # SRLI
                        val = rs1_val >> (shamt & 0x1F)
                        instr_str = f"srli x{rd}, x{rs1_idx}, {shamt & 0x1F}"
                    elif funct7 == 0b0100000: # SRAI
                        val = to_s32(rs1_val) >> (shamt & 0x1F)
                        instr_str = f"srai x{rd}, x{rs1_idx}, {shamt & 0x1F}"
                    else:
                        raise ValueError(f"Unknown IMM shift funct7=0b{funct7:07b}")
                elif funct3 == 0b110: # ORI
                    val = rs1_val | to_u32(imm)
                    instr_str = f"ori x{rd}, x{rs1_idx}, {imm}"
                elif funct3 == 0b111: # ANDI
                    val = rs1_val & to_u32(imm)
                    instr_str = f"andi x{rd}, x{rs1_idx}, {imm}"
                else:
                    raise ValueError(f"Unknown IMM funct3=0b{funct3:03b}")
                self._reg_write(rd, val)

            # ---- R-type ALU ----
            elif opcode == OPC_REG:
                if funct3 == 0b000:
                    if funct7 == 0b0000000:   # ADD
                        val = to_s32(rs1_val) + to_s32(rs2_val)
                        instr_str = f"add x{rd}, x{rs1_idx}, x{rs2_idx}"
                    elif funct7 == 0b0100000: # SUB
                        val = to_s32(rs1_val) - to_s32(rs2_val)
                        instr_str = f"sub x{rd}, x{rs1_idx}, x{rs2_idx}"
                    else:
                        raise ValueError(f"Unknown REG funct7=0b{funct7:07b} for funct3=000")
                elif funct3 == 0b001: # SLL
                    val = rs1_val << (rs2_val & 0x1F)
                    instr_str = f"sll x{rd}, x{rs1_idx}, x{rs2_idx}"
                elif funct3 == 0b010: # SLT (signed)
                    val = 1 if to_s32(rs1_val) < to_s32(rs2_val) else 0
                    instr_str = f"slt x{rd}, x{rs1_idx}, x{rs2_idx}"
                elif funct3 == 0b011: # SLTU (unsigned)
                    val = 1 if rs1_val < rs2_val else 0
                    instr_str = f"sltu x{rd}, x{rs1_idx}, x{rs2_idx}"
                elif funct3 == 0b100: # XOR
                    val = rs1_val ^ rs2_val
                    instr_str = f"xor x{rd}, x{rs1_idx}, x{rs2_idx}"
                elif funct3 == 0b101:
                    if funct7 == 0b0000000:   # SRL
                        val = rs1_val >> (rs2_val & 0x1F)
                        instr_str = f"srl x{rd}, x{rs1_idx}, x{rs2_idx}"
                    elif funct7 == 0b0100000: # SRA
                        val = to_s32(rs1_val) >> (rs2_val & 0x1F)
                        instr_str = f"sra x{rd}, x{rs1_idx}, x{rs2_idx}"
                    else:
                        raise ValueError(f"Unknown REG shift funct7=0b{funct7:07b}")
                elif funct3 == 0b110: # OR
                    val = rs1_val | rs2_val
                    instr_str = f"or x{rd}, x{rs1_idx}, x{rs2_idx}"
                elif funct3 == 0b111: # AND
                    val = rs1_val & rs2_val
                    instr_str = f"and x{rd}, x{rs1_idx}, x{rs2_idx}"
                else:
                    raise ValueError(f"Unknown REG funct3=0b{funct3:03b}")
                self._reg_write(rd, val)

            else:
                raw_hex = f"0x{instr:08X}"
                raise ValueError(
                    f"Instrucción no reconocida: opcode=0b{opcode:07b} ({raw_hex})"
                )

        except (ValueError, MemoryError) as e:
            self.last_error = str(e)
            self.last_instruction = instr_str
            # Advance PC even on unrecognized instructions so user can continue
            self.pc = next_pc
            self.step_count += 1
            return {
                "ok": False,
                "error": self.last_error,
                "pc_before": pc_before,
                "instr_hex": f"0x{instr:08X}",
                "instr_str": instr_str,
                "step": self.step_count,
                "reg_changes": self._build_reg_changes(regs_before),
            }

        self.last_instruction = instr_str
        self.pc = next_pc
        self.step_count += 1
        return {
            "ok": True,
            "pc_before": pc_before,
            "instr_hex": f"0x{instr:08X}",
            "instr_str": instr_str,
            "step": self.step_count,
            "reg_changes": self._build_reg_changes(regs_before),
        }

    # ------------------------------------------------------------------
    # Register diff helper
    # ------------------------------------------------------------------
    def _build_reg_changes(self, regs_before: list) -> list:
        """Return list of registers that changed, with old and new values."""
        changes = []
        for i in range(32):
            old_u = to_u32(regs_before[i])
            new_u = to_u32(self.regs[i])
            if old_u != new_u:
                changes.append({
                    "index": i,
                    "abi":   REG_NAMES[i],
                    "old_hex":  f"0x{old_u:08X}",
                    "old_dec":  str(to_s32(old_u)),
                    "old_udec": str(old_u),
                    "new_hex":  f"0x{new_u:08X}",
                    "new_dec":  str(to_s32(new_u)),
                    "new_udec": str(new_u),
                })
        return changes

    # ------------------------------------------------------------------
    # State snapshot
    # ------------------------------------------------------------------
    def get_state(self) -> dict:
        regs_out = []
        for i in range(32):
            val = to_u32(self.regs[i])
            regs_out.append({
                "index": i,
                "abi":   REG_NAMES[i],
                "hex":   f"0x{val:08X}",
                "dec":   str(to_s32(val)),
                "udec":  str(val),
            })
        return {
            "pc":      f"0x{to_u32(self.pc):08X}",
            "pc_dec":  to_u32(self.pc),
            "halted":  self.halted,
            "loaded":  self.loaded,
            "step_count": self.step_count,
            "last_instruction": self.last_instruction,
            "last_error": self.last_error,
            "registers": regs_out,
        }

    def get_memory_range(self, start: int, length: int) -> list[dict]:
        """Return memory bytes as list of {addr, byte, ascii} dicts."""
        start = max(0, min(start, MEMORY_SIZE - 1))
        length = max(1, min(length, 512))
        rows = []
        for addr in range(start, min(start + length, MEMORY_SIZE)):
            b = self.memory[addr]
            rows.append({
                "addr": f"0x{addr:08X}",
                "byte": f"0x{b:02X}",
                "dec":  str(b),
                "ascii": chr(b) if 0x20 <= b < 0x7F else ".",
            })
        return rows

    def reset(self) -> None:
        """Reset CPU state but keep memory."""
        self.regs = [0] * 32
        self.pc = 0
        self.halted = False
        self.last_instruction = ""
        self.last_error = ""
        self.step_count = 0
