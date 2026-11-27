// Xtc coprocessor for PicoRV32.
// Reserved encodings receive no PCPI response and trap in the CPU.
// DTCM port B returns a requested 128-bit row on the next cycle.
// Vector writes are traced in the same cycle as pcpi_ready.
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

  // Trace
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
  wire load_done = rst_n && pcpi_valid && load_pending;

  wire xld = start && opcode == 7'h0b && funct3 == 3'd0
                   && funct7 == 7'd0 && !rd[4];

  wire xst = start && opcode == 7'h2b && funct3 == 3'd0
                   && funct7[6:4] == 3'd0 && rd == 5'd0;

  wire xbc = start && opcode == 7'h0b && funct3 == 3'd1
                   && funct7 == 7'd0 && rs2 == 5'd0 && !rd[4];

  wire xmv = start && opcode == 7'h2b && funct3 == 3'd1
                   && !funct7[6] && rs1 == 5'd0 && rs2 == 5'd0;

  wire xmac = start && opcode == 7'h0b && funct3 == 3'd2
                    && funct7 == 7'd0 && !rd[4] && !rs1[4]
                    && !rs2[4] && rs2[1:0] == 2'd0;

  wire xadd = start && opcode == 7'h0b && funct3 == 3'd3
                    && funct7 == 7'd0 && !rd[4] && !rs1[4] && !rs2[4];


  wire xrq = start && opcode == 7'h0b && funct3 == 3'd4 && !rd[4];

  wire xexp = start && opcode == 7'h0b && funct3 == 3'd5
                    && funct7[6:4] == 3'd0 && rs2 == 5'd0 && !rd[4];

  wire xmax = start && opcode == 7'h2b && funct3 == 3'd2
                    && funct7[6:4] == 3'd0 && rs2 == 5'd0;

  wire xsum = start && opcode == 7'h2b && funct3 == 3'd3
                    && funct7[6:4] == 3'd0 && rs2 == 5'd0;

  wire xrcp = start && opcode == 7'h2b && funct3 == 3'd4
                    && funct7 == 7'd0 && rs2 == 5'd0;

  wire xisqrt = start && opcode == 7'h2b && funct3 == 3'd5
                      && funct7 == 7'd0 && rs2 == 5'd0;

  function automatic logic [31:0] mac_word(
    input logic [31:0] accumulator,
    input logic [127:0] activations,
    input logic [127:0] weights
  );
    logic signed [31:0] dot;
    logic signed [15:0] product;

    dot = 32'sd0;
    for (int i = 0; i < 16; i++) begin
      product = $signed(activations[8*i +: 8])
              * $signed(weights[8*i +: 8]);
      dot = dot + $signed({{16{product[15]}}, product});
    end
    mac_word = accumulator + dot;
  endfunction

  function automatic logic [7:0] sat_add_byte(
    input logic [7:0] a,
    input logic [7:0] b
  );
    logic signed [8:0] sum;

    sum = $signed({a[7], a}) + $signed({b[7], b});
    if (sum > 9'sd127)
      sat_add_byte = 8'h7f;
    else if (sum < -9'sd128)
      sat_add_byte = 8'h80;
    else
      sat_add_byte = sum[7:0];
  endfunction

  function automatic logic [7:0] rq_byte(
    input logic [31:0] word_value,
    input logic [31:0] multiplier,
    input logic [5:0]  shift,
    input logic        relu
  );
    logic signed [63:0] product;
    logic signed [64:0] rounded;
    logic signed [64:0] shifted;

    product = $signed(word_value) * $signed(multiplier);
    // The product plus rounding bias can be +2^63.
    rounded = $signed({product[63], product});
    if (shift != 6'd0)
      rounded = rounded + (65'sd1 << (shift - 6'd1));

    shifted = rounded >>> shift;
    if (relu && shifted < 65'sd0)
      rq_byte = 8'd0;
    else if (shifted > 65'sd127)
      rq_byte = 8'h7f;
    else if (shifted < -65'sd128)
      rq_byte = 8'h80;
    else
      rq_byte = shifted[7:0];
  endfunction

  function automatic logic [31:0] max_signed_bytes(
    input logic [127:0] vector_value,
    input logic [31:0]  scalar_value
  );
    logic signed [31:0] maximum;
    logic signed [31:0] byte_value;

    maximum = $signed(scalar_value);
    for (int i = 0; i < 16; i++) begin
      byte_value = $signed({{24{vector_value[8*i + 7]}}, vector_value[8*i +: 8]});
      if (byte_value > maximum)
        maximum = byte_value;
    end
    max_signed_bytes = maximum;
  endfunction

  // Frozen EXP_LUT from docs/ISA_SPEC.md, in index order.
  // All entries at indices 100 through 255 are zero.
  localparam logic [799:0] EXP_LUT = {
    8'd255, 8'd240, 8'd225, 8'd211, 8'd199, 8'd187, 8'd175, 8'd165,
    8'd155, 8'd145, 8'd136, 8'd128, 8'd120, 8'd113, 8'd106, 8'd100,
    8'd94,  8'd88,  8'd83,  8'd78,  8'd73,  8'd69,  8'd64,  8'd61,
    8'd57,  8'd53,  8'd50,  8'd47,  8'd44,  8'd42,  8'd39,  8'd37,
    8'd35,  8'd32,  8'd30,  8'd29,  8'd27,  8'd25,  8'd24,  8'd22,
    8'd21,  8'd20,  8'd18,  8'd17,  8'd16,  8'd15,  8'd14,  8'd14,
    8'd13,  8'd12,  8'd11,  8'd11,  8'd10,  8'd9,   8'd9,   8'd8,
    8'd8,   8'd7,   8'd7,   8'd6,   8'd6,   8'd6,   8'd5,   8'd5,
    8'd5,   8'd4,   8'd4,   8'd4,   8'd4,   8'd3,   8'd3,   8'd3,
    8'd3,   8'd3,   8'd2,   8'd2,   8'd2,   8'd2,   8'd2,   8'd2,
    8'd2,   8'd2,   8'd2,   8'd1,   8'd1,   8'd1,   8'd1,   8'd1,
    8'd1,   8'd1,   8'd1,   8'd1,   8'd1,   8'd1,   8'd1,   8'd1,
    8'd1,   8'd1,   8'd1,   8'd1
  };

  function automatic logic [7:0] exp_byte(
    input logic [31:0] scalar_value,
    input logic [7:0]  byte_value
  );
    logic signed [32:0] difference;
    logic [6:0] reverse_index;

    difference = $signed({scalar_value[31], scalar_value})
               - $signed({{25{byte_value[7]}}, byte_value});
    // The packed constant places entry zero in its most significant byte.
    reverse_index = 7'd99 - difference[6:0];
    if (difference <= 33'sd0)
      exp_byte = EXP_LUT[799:792];
    else if (difference >= 33'sd100)
      exp_byte = 8'd0;
    else
      exp_byte = EXP_LUT[8*reverse_index +: 8];
  endfunction

  function automatic logic [31:0] sum_unsigned_bytes(
    input logic [127:0] vector_value,
    input logic [31:0]  scalar_value
  );
    logic [11:0] byte_sum;

    byte_sum = 12'd0;
    for (int i = 0; i < 16; i++)
      byte_sum = byte_sum + {4'd0, vector_value[8*i +: 8]};
    sum_unsigned_bytes = scalar_value + {20'd0, byte_sum};
  endfunction

  function automatic logic [31:0] isqrt_u32(
    input logic [31:0] value
  );
    logic [31:0] remainder;
    logic [31:0] root;
    logic [31:0] bit_mask;
    logic [31:0] trial;

    remainder = value;
    root = 32'd0;
    bit_mask = 32'h4000_0000;
    for (int i = 0; i < 16; i++) begin
      trial = root + bit_mask;
      if (remainder >= trial) begin
        remainder = remainder - trial;
        root = (root >> 1) + bit_mask;
      end else begin
        root = root >> 1;
      end
      bit_mask = bit_mask >> 2;
    end
    isqrt_u32 = root;
  endfunction

  assign dtcm_b_req   = xld || xst;
  assign dtcm_b_we    = xst;
  assign dtcm_b_addr  = (pcpi_rs1 + pcpi_rs2) & 32'hfffffff0;
  assign dtcm_b_wdata = xst ? vregs[vs] : 128'd0;
  assign dtcm_b_wmask = xst ? 16'hffff : 16'd0;

  assign pcpi_wait  = xld;
  assign pcpi_ready = load_done || xst || xbc || xmv || xmac || xadd
                    || xrq || xexp || xmax || xsum || xrcp || xisqrt;
  assign pcpi_wr = xmv || xmax || xsum || xrcp || xisqrt;

  always_comb begin
    pcpi_rd = 32'd0;
    if (xmv)
      pcpi_rd = vregs[vs][32*lane +: 32];
    else if (xmax)
      pcpi_rd = max_signed_bytes(vregs[vs], pcpi_rs1);
    else if (xsum)
      pcpi_rd = sum_unsigned_bytes(vregs[vs], pcpi_rs1);
    else if (xrcp)
      pcpi_rd = pcpi_rs1 == 32'd0 ? 32'hffff_ffff : 32'h8000_0000 / pcpi_rs1;
    else if (xisqrt)
      pcpi_rd = isqrt_u32(pcpi_rs1);
  end

  assign trace_vd_valid = load_done || xbc || xmac || xadd || xrq || xexp;
  assign trace_vd_idx   = rd[3:0];

  always_comb begin
    trace_vd_data = 128'd0;

    if (load_done) begin
      trace_vd_data = dtcm_b_rdata;
    end else if (xbc) begin
      trace_vd_data = {4{pcpi_rs1}};
    end else if (xmac) begin
      for (int j = 0; j < 4; j++) begin
        trace_vd_data[32*j +: 32] = mac_word(
          vregs[rd[3:0]][32*j +: 32],
          vregs[rs1[3:0]],
          vregs[rs2[3:0] + j[3:0]]
        );
      end
    end else if (xadd) begin
      for (int i = 0; i < 16; i++) begin
        trace_vd_data[8*i +: 8] = sat_add_byte(
          vregs[rs1[3:0]][8*i +: 8],
          vregs[rs2[3:0]][8*i +: 8]
        );
      end
    end else if (xrq) begin
      // Preserve the three destination words outside the selected lane.
      trace_vd_data = vregs[rd[3:0]];
      for (int i = 0; i < 4; i++) begin
        trace_vd_data[32*lane + 8*i +: 8] = rq_byte(
          vregs[vs][32*i +: 32],
          pcpi_rs1,
          pcpi_rs2[5:0],
          funct7[6]
        );
      end
    end else if (xexp) begin
      for (int i = 0; i < 16; i++)
        trace_vd_data[8*i +: 8] = exp_byte(pcpi_rs1, vregs[vs][8*i +: 8]);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      load_pending <= 1'b0;
      for (int i = 0; i < 16; i++)
        vregs[i] <= 128'd0;
    end else begin
      load_pending <= xld;
      if (trace_vd_valid)
        vregs[trace_vd_idx] <= trace_vd_data;
    end
  end
endmodule