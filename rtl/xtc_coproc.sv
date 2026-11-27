// Xtc coprocessor: EMPTY STUB. It accepts no instruction, so every Xtc instruction
// (CUSTOM-0 0x0B, CUSTOM-1 0x2B) ends in PicoRV32's illegal-instruction trap.
// Your job is to fill this in. The port list below is fixed: soc_top and the
// simulation harness depend on it.
//
// ---------------------------------------------------------------------------
// PCPI handshake (PicoRV32 "Pico Co-Processor Interface")
// ---------------------------------------------------------------------------
// When the core decodes an instruction it does not implement itself, it raises
// pcpi_valid and holds pcpi_insn, pcpi_rs1, pcpi_rs2 (the values of x[rs1], x[rs2])
// stable until the instruction is finished. The core waits; nothing else retires.
//
//   * pcpi_valid is also raised for RV32M instructions, which PicoRV32 handles with
//     its own internal units. Decode the opcode and ignore anything that is not yours.
//   * To finish, raise pcpi_ready for exactly one cycle. In that same cycle set
//     pcpi_wr = 1 and pcpi_rd = result if the instruction writes rd, else pcpi_wr = 0.
//     pcpi_valid drops at the next clock edge.
//   * TIMEOUT: if neither pcpi_wait nor pcpi_ready is high within 16 cycles of
//     pcpi_valid rising, the core declares the instruction illegal and traps. An
//     instruction that takes longer than that must raise pcpi_wait (it may do so in
//     the first cycle) and keep it high until the cycle of pcpi_ready.
//   * Reserved encodings: simply never answer them; the timeout turns them into the
//     required illegal-instruction trap.
//
// ---------------------------------------------------------------------------
// DTCM port B (128-bit, 1-cycle read latency)
// ---------------------------------------------------------------------------
// Drive dtcm_b_req in cycle N with dtcm_b_addr (byte address; only bits [17:4] are used,
// so the access is always to the 16-byte row containing it). For a write also drive
// dtcm_b_we = 1, dtcm_b_wdata and dtcm_b_wmask (bit i enables byte i). For a read,
// dtcm_b_rdata holds the row in cycle N+1. The core uses port A at the same time; the
// two ports never stall each other.
//
// ---------------------------------------------------------------------------
// Trace interface (simulation only, removed by synthesis because nothing uses it)
// ---------------------------------------------------------------------------
// The harness prints one commit-trace line per retired instruction and compares it
// with the ISS. For an instruction that writes a vector register, raise
// trace_vd_valid for one cycle, together with pcpi_ready of that instruction, with
// trace_vd_idx = the register number and trace_vd_data = its new 128-bit value
// (byte 0 in bits [7:0]). Report the architectural value even if your design writes
// the register file later. Keep trace_vd_valid low at all other times.
module xtc_coproc (
  input  logic         clk,
  input  logic         rst_n,

  // PCPI
  input  logic         pcpi_valid,
  input  logic [31:0]  pcpi_insn,
  input  logic [31:0]  pcpi_rs1,
  input  logic [31:0]  pcpi_rs2,
  output logic         pcpi_wr,
  output logic [31:0]  pcpi_rd,
  output logic         pcpi_wait,
  output logic         pcpi_ready,

  // DTCM port B
  output logic         dtcm_b_req,
  output logic         dtcm_b_we,
  output logic [31:0]  dtcm_b_addr,
  output logic [127:0] dtcm_b_wdata,
  output logic [15:0]  dtcm_b_wmask,
  input  logic [127:0] dtcm_b_rdata,

  // trace (simulation only)
  output logic         trace_vd_valid,
  output logic [3:0]   trace_vd_idx,
  output logic [127:0] trace_vd_data
);
    logic [127:0] vregs [0:15];
  logic         load_pending;

  wire [6:0] opcode = pcpi_insn[6:0];
  wire [2:0] funct3 = pcpi_insn[14:12];
  wire [6:0] funct7 = pcpi_insn[31:25];
  wire [4:0] rd     = pcpi_insn[11:7];
  wire [4:0] rs1    = pcpi_insn[19:15];
  wire [4:0] rs2    = pcpi_insn[24:20];
  wire [3:0] vs     = funct7[3:0];
  wire [1:0] lane   = funct7[5:4];

  wire start = rst_n && pcpi_valid && !load_pending;

  wire xld = start && opcode == 7'h0b && funct3 == 3'd0
                   && funct7 == 7'd0 && !rd[4];
  wire xst = start && opcode == 7'h2b && funct3 == 3'd0
                   && funct7[6:4] == 3'd0 && rd == 5'd0;
  wire xbc = start && opcode == 7'h0b && funct3 == 3'd1
                   && funct7 == 7'd0 && rs2 == 5'd0 && !rd[4];
  wire xmv = start && opcode == 7'h2b && funct3 == 3'd1
                   && !funct7[6] && rs1 == 5'd0 && rs2 == 5'd0;
  wire load_done = rst_n && pcpi_valid && load_pending;

  assign dtcm_b_req   = xld || xst;
  assign dtcm_b_we    = xst;
  assign dtcm_b_addr  = (pcpi_rs1 + pcpi_rs2) & 32'hfffffff0;
  assign dtcm_b_wdata = xst ? vregs[vs] : 128'd0;
  assign dtcm_b_wmask = xst ? 16'hffff : 16'd0;

  assign pcpi_wait  = xld;
  assign pcpi_ready = load_done || xst || xbc || xmv;
  assign pcpi_wr    = xmv;
  assign pcpi_rd    = xmv ? vregs[vs][32 * lane +: 32] : 32'd0;

  assign trace_vd_valid = load_done || xbc;
  assign trace_vd_idx   = rd[3:0];
  assign trace_vd_data  = load_done ? dtcm_b_rdata : {4{pcpi_rs1}};

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      load_pending <= 1'b0;
      for (int i = 0; i < 16; i++)
        vregs[i] <= 128'd0;
    end else begin
      load_pending <= xld;
      if (trace_vd_valid)
        vregs[rd[3:0]] <= trace_vd_data;
    end
  end
endmodule
