// Xtc coprocessor for PicoRV32 — Timing & Area Optimized Base + Phase 2 Extensions
// Implements all 12 CUSTOM-0 / CUSTOM-1 instructions and traps all 28 reserved encodings.
// Phase 2 extensions live in CUSTOM-2 (0x5B) and are guarded by XTC_NO_* switches.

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

    // =========================================================================
    // Architectural State: 16 x 128-bit Vector Registers
    // =========================================================================
    logic [127:0] vrf [0:15];

    // =========================================================================
    // Instruction Decode & Reserved-Encoding Check (R1..R28)
    // =========================================================================
    wire [6:0] opcode   = pcpi_insn[6:0];
    wire [4:0] rd       = pcpi_insn[11:7];
    wire [2:0] funct3   = pcpi_insn[14:12];
    wire [4:0] rs1      = pcpi_insn[19:15];
    wire [4:0] rs2      = pcpi_insn[24:20];
    wire [6:0] funct7   = pcpi_insn[31:25];

    wire [3:0] vd       = rd[3:0];
    wire [3:0] vs1      = rs1[3:0];
    wire [3:0] vs2      = rs2[3:0];
    wire [1:0] vs2_grp  = rs2[3:2];
    wire [3:0] vs_f7    = funct7[3:0];
    wire [1:0] k_f7     = funct7[5:4];
    wire       r_f7     = funct7[6];

    wire is_c0 = (opcode == 7'b0001011); // CUSTOM-0 (0x0B)
    wire is_c1 = (opcode == 7'b0101011); // CUSTOM-1 (0x2B)
    wire is_c2 = (opcode == 7'b1011011); // CUSTOM-2 (0x5B)

    wire dec_xld    = is_c0 && (funct3 == 3'b000) && !rd[4] && (funct7 == 7'd0);
    wire dec_xbcw   = is_c0 && (funct3 == 3'b001) && !rd[4] && (funct7 == 7'd0) && (rs2 == 5'd0);
    wire dec_xmac4  = is_c0 && (funct3 == 3'b010) && !rd[4] && (funct7 == 7'd0) && !rs1[4] && !rs2[4] && (rs2[1:0] == 2'b00);
    wire dec_xaddb  = is_c0 && (funct3 == 3'b011) && !rd[4] && (funct7 == 7'd0) && !rs1[4] && !rs2[4];
    wire dec_xrq    = is_c0 && (funct3 == 3'b100) && !rd[4];
    wire dec_xexp   = is_c0 && (funct3 == 3'b101) && !rd[4] && (funct7[6:4] == 3'd0) && (rs2 == 5'd0);

    wire dec_xst    = is_c1 && (funct3 == 3'b000) && (funct7[6:4] == 3'd0) && (rd == 5'd0);
    wire dec_xmvx   = is_c1 && (funct3 == 3'b001) && !funct7[6] && (rs1 == 5'd0) && (rs2 == 5'd0);
    wire dec_xmax   = is_c1 && (funct3 == 3'b010) && (funct7[6:4] == 3'd0) && (rs2 == 5'd0);
    wire dec_xsum   = is_c1 && (funct3 == 3'b011) && (funct7[6:4] == 3'd0) && (rs2 == 5'd0);
    wire dec_xrcp   = is_c1 && (funct3 == 3'b100) && (funct7 == 7'd0) && (rs2 == 5'd0);
    wire dec_xisqrt = is_c1 && (funct3 == 3'b101) && (funct7 == 7'd0) && (rs2 == 5'd0);

`ifndef XTC_NO_SOFTMAX_OPT
    wire dec_xmaskz  = is_c2 && (funct3 == 3'b000) && !rd[4] && (funct7[6:4] == 3'd0) && (rs2 == 5'd0);
    wire dec_xsmnorm = is_c2 && (funct3 == 3'b001) && !rd[4] && (funct7[6:4] == 3'd0) && (rs2 == 5'd0);
`else
    wire dec_xmaskz  = 1'b0;
    wire dec_xsmnorm = 1'b0;
`endif

`ifndef XTC_NO_STREAM_MV
    wire dec_xsdot4  = is_c2 && (funct3 == 3'b010) && !rd[4] && (funct7[6:1] == 6'd0);
`else
    wire dec_xsdot4  = 1'b0;
`endif

`ifndef XTC_NO_PROJ16
`ifndef XTC_NO_STREAM_MV
`define SS26_PROJ16_ENABLED
`endif
`endif
`ifdef SS26_PROJ16_ENABLED
    wire proj_opcode = opcode == 7'h7b && rd == 0;
    wire proj_scale = proj_opcode && funct3 == 0 && funct7 == 0 && rs2 == 0;
    wire proj_run = proj_opcode && funct3 == 1 && funct7[6:1] == 0;
    logic proj_active;
    logic [31:0] weight_ptr, param_ptr, norm_factor, raw_m;
    logic [1:0] proj_lane;
    // Fixed-width partial products keep the scale fold off the dot-product path.
    logic [31:0] p00, p01, p10, p11;
    logic [32:0] cross_sum;
    logic [31:16] lo_saved;
    logic [15:0] unused_lo_saved_low;
    logic [31:0] hi_saved;
    logic [33:15] middle;
    logic [14:0] unused_middle_low;
    logic [30:0] high_part;
    logic unused_high_part_msb;
    wire [31:0] folded = {high_part, middle[15]};
`else
    wire proj_active = 1'b0;
    wire proj_scale = 1'b0;
    wire proj_run = 1'b0;
`endif
`ifndef XTC_NO_VSCATTER
    wire scatter = opcode == 7'h7b && funct3 == 2 && funct7 == 0 && rd == 0;
    logic [127:0] scatter_data;
    logic [31:0] scatter_src, scatter_dst;
    logic [5:0] scatter_count;
`else
    wire scatter = 1'b0;
`endif

    wire valid_insn = dec_xld | dec_xbcw | dec_xmac4 | dec_xaddb | dec_xrq | dec_xexp |
                      dec_xst | dec_xmvx | dec_xmax  | dec_xsum  | dec_xrcp | dec_xisqrt |
                      dec_xmaskz | dec_xsmnorm | dec_xsdot4 | proj_scale | proj_run | scatter;

    // =========================================================================
    // FSM & Shared Pipeline / Iterative Registers
    // =========================================================================
    typedef enum logic [3:0] {
        S_IDLE    = 4'd0,
        S_XLD_CAP = 4'd1,
        S_MAC_S2  = 4'd2,
        S_RQ      = 4'd3,
        S_RCP     = 4'd4,
        S_ISQRT   = 4'd5,
        S_DONE    = 4'd6,
        S_SMNORM  = 4'd7,
        S_SDOT    = 4'd8,
        S_PARAM = 4'd9, S_PARAM_CAP = 4'd10,
        S_SC_READ = 4'd11, S_SC_CAP = 4'd12, S_SC_WRITE = 4'd13
    } state_t;

    state_t      state;
    logic [3:0]  vd_q;
    logic [3:0]  vs_q;
    logic [1:0]  k_q;
    logic        r_q;
    logic [31:0] done_rd_q;
    logic [4:0]  cnt_q;

    // XMAC4 Stage-1 -> Stage-2 pipeline registers (4 ch x 4 partial sums)
    logic signed [17:0] mac_p_q [0:15];

    // XRQ shared 17x32 multiplier + accumulator registers (rq_m_q shared with XSMNORM)
    logic signed [31:0] rq_m_q;
    logic [5:0]         rq_s_q;
    logic signed [48:0] rq_plo_q;
    logic signed [47:0] rq_phi_q;
    logic [23:0]        rq_buf_q;

`ifndef XTC_NO_SOFTMAX_OPT
    logic [95:0]        sm_buf_q;
`endif

`ifndef XTC_NO_STREAM_MV
    logic [31:0]        sdot_addr_q;
    logic [31:0]        sdot_row_base_q;
    logic [11:0]        sdot_stride_q;
    logic [3:0]         sdot_nchunks_m1_q;
    logic [1:0]         sdot_row_q;
    logic [3:0]         sdot_k_q;
    logic               sdot_req_done_q;
    logic               sdot_d1_valid_q;
    logic [1:0]         sdot_d1_row_q;
    logic [3:0]         sdot_d1_k_q;
    logic               sdot_d2_valid_q;
    logic [1:0]         sdot_d2_row_q;
    logic signed [17:0] sdot_p_q [0:3];
    logic [31:0]        sdot_acc_q [0:3];
`endif

    // XRCP iterative restoring divider registers
    logic [31:0] div_d_q;
    logic [31:0] div_rem_q;
    logic [30:0] div_quot_q;

    // XISQRT iterative restoring square-root registers
    logic [31:0] sqrt_rad_q;
    logic [16:0] sqrt_rem_q;
    logic [15:0] sqrt_root_q;

    // =========================================================================
    // Vector Register Reads & DTCM Address
    // =========================================================================
    wire [127:0] v_vs1   = vrf[vs1];
    wire [127:0] v_vs2   = vrf[vs2];
    wire [127:0] v_vs_f7 = vrf[vs_f7];
    wire [127:0] v_vd_q  = vrf[vd_q];
    wire [127:0] v_vs_q  = vrf[vs_q];

    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] addr_sum = pcpi_rs1 + pcpi_rs2;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [31:0] addr_aligned = {addr_sum[31:4], 4'b0000};

    // =========================================================================
    // 1. XMV.X Datapath (1 cycle)
    // =========================================================================
    logic [31:0] xmv_res;
    always_comb begin
        case (k_f7)
            2'd0: xmv_res = v_vs_f7[31:0];
            2'd1: xmv_res = v_vs_f7[63:32];
            2'd2: xmv_res = v_vs_f7[95:64];
            2'd3: xmv_res = v_vs_f7[127:96];
        endcase
    end

    // =========================================================================
    // 2. XADD.B Datapath (1 cycle, 16-lane saturating signed int8 add)
    // =========================================================================
    logic [127:0] xaddb_res;
    genvar ga;
    generate
        for (ga = 0; ga < 16; ga = ga + 1) begin : gen_xaddb
            wire signed [7:0] a_b  = v_vs1[ga*8 +: 8];
            wire signed [7:0] b_b  = v_vs2[ga*8 +: 8];
            wire signed [8:0] sum9 = $signed({a_b[7], a_b}) + $signed({b_b[7], b_b});
            always_comb begin
                if (sum9 > 9'sd127)
                    xaddb_res[ga*8 +: 8] = 8'h7F;
                else if (sum9 < -9'sd128)
                    xaddb_res[ga*8 +: 8] = 8'h80;
                else
                    xaddb_res[ga*8 +: 8] = sum9[7:0];
            end
        end
    endgenerate

    // =========================================================================
    // 3. XMAX Datapath (1 cycle, balanced 4-level signed comparator tree)
    // =========================================================================
    wire signed [7:0] max_l1 [0:7];
    wire signed [7:0] max_l2 [0:3];
    wire signed [7:0] max_l3 [0:1];
    wire signed [7:0] max_b;

    genvar gm;
    generate
        for (gm = 0; gm < 8; gm = gm + 1) begin : gen_max_l1
            wire signed [7:0] x0 = v_vs_f7[(2*gm)*8   +: 8];
            wire signed [7:0] x1 = v_vs_f7[(2*gm+1)*8 +: 8];
            assign max_l1[gm] = (x0 > x1) ? x0 : x1;
        end
        for (gm = 0; gm < 4; gm = gm + 1) begin : gen_max_l2
            assign max_l2[gm] = (max_l1[2*gm] > max_l1[2*gm+1]) ? max_l1[2*gm] : max_l1[2*gm+1];
        end
        for (gm = 0; gm < 2; gm = gm + 1) begin : gen_max_l3
            assign max_l3[gm] = (max_l2[2*gm] > max_l2[2*gm+1]) ? max_l2[2*gm] : max_l2[2*gm+1];
        end
    endgenerate

    assign max_b = (max_l3[0] > max_l3[1]) ? max_l3[0] : max_l3[1];
    wire [31:0] max_b_ext = {{24{max_b[7]}}, max_b};
    wire [31:0] xmax_res  = ($signed(pcpi_rs1) > $signed(max_b_ext)) ? pcpi_rs1 : max_b_ext;

    // =========================================================================
    // 4. XSUM Datapath (1 cycle, balanced 4-level unsigned byte adder tree)
    // =========================================================================
    wire [8:0]  sum_l1 [0:7];
    wire [9:0]  sum_l2 [0:3];
    wire [10:0] sum_l3 [0:1];
    wire [11:0] sum_l4;

    genvar gs;
    generate
        for (gs = 0; gs < 8; gs = gs + 1) begin : gen_sum_l1
            assign sum_l1[gs] = {1'b0, v_vs_f7[(2*gs)*8 +: 8]} + {1'b0, v_vs_f7[(2*gs+1)*8 +: 8]};
        end
        for (gs = 0; gs < 4; gs = gs + 1) begin : gen_sum_l2
            assign sum_l2[gs] = {1'b0, sum_l1[2*gs]} + {1'b0, sum_l1[2*gs+1]};
        end
        for (gs = 0; gs < 2; gs = gs + 1) begin : gen_sum_l3
            assign sum_l3[gs] = {1'b0, sum_l2[2*gs]} + {1'b0, sum_l2[2*gs+1]};
        end
    endgenerate

    assign sum_l4 = {1'b0, sum_l3[0]} + {1'b0, sum_l3[1]};
    wire [31:0] xsum_res = pcpi_rs1 + {20'd0, sum_l4};

    // =========================================================================
    // 5. XEXP Datapath (1 cycle, frozen EXP_LUT[0..99], 0 for d >= 100)
    // =========================================================================
    function automatic logic [7:0] exp_lut_fn(input logic [6:0] idx);
        case (idx)
            7'd0:  exp_lut_fn = 8'd255;
            7'd1:  exp_lut_fn = 8'd240;
            7'd2:  exp_lut_fn = 8'd225;
            7'd3:  exp_lut_fn = 8'd211;
            7'd4:  exp_lut_fn = 8'd199;
            7'd5:  exp_lut_fn = 8'd187;
            7'd6:  exp_lut_fn = 8'd175;
            7'd7:  exp_lut_fn = 8'd165;
            7'd8:  exp_lut_fn = 8'd155;
            7'd9:  exp_lut_fn = 8'd145;
            7'd10: exp_lut_fn = 8'd136;
            7'd11: exp_lut_fn = 8'd128;
            7'd12: exp_lut_fn = 8'd120;
            7'd13: exp_lut_fn = 8'd113;
            7'd14: exp_lut_fn = 8'd106;
            7'd15: exp_lut_fn = 8'd100;
            7'd16: exp_lut_fn = 8'd94;
            7'd17: exp_lut_fn = 8'd88;
            7'd18: exp_lut_fn = 8'd83;
            7'd19: exp_lut_fn = 8'd78;
            7'd20: exp_lut_fn = 8'd73;
            7'd21: exp_lut_fn = 8'd69;
            7'd22: exp_lut_fn = 8'd64;
            7'd23: exp_lut_fn = 8'd61;
            7'd24: exp_lut_fn = 8'd57;
            7'd25: exp_lut_fn = 8'd53;
            7'd26: exp_lut_fn = 8'd50;
            7'd27: exp_lut_fn = 8'd47;
            7'd28: exp_lut_fn = 8'd44;
            7'd29: exp_lut_fn = 8'd42;
            7'd30: exp_lut_fn = 8'd39;
            7'd31: exp_lut_fn = 8'd37;
            7'd32: exp_lut_fn = 8'd35;
            7'd33: exp_lut_fn = 8'd32;
            7'd34: exp_lut_fn = 8'd30;
            7'd35: exp_lut_fn = 8'd29;
            7'd36: exp_lut_fn = 8'd27;
            7'd37: exp_lut_fn = 8'd25;
            7'd38: exp_lut_fn = 8'd24;
            7'd39: exp_lut_fn = 8'd22;
            7'd40: exp_lut_fn = 8'd21;
            7'd41: exp_lut_fn = 8'd20;
            7'd42: exp_lut_fn = 8'd18;
            7'd43: exp_lut_fn = 8'd17;
            7'd44: exp_lut_fn = 8'd16;
            7'd45: exp_lut_fn = 8'd15;
            7'd46: exp_lut_fn = 8'd14;
            7'd47: exp_lut_fn = 8'd14;
            7'd48: exp_lut_fn = 8'd13;
            7'd49: exp_lut_fn = 8'd12;
            7'd50: exp_lut_fn = 8'd11;
            7'd51: exp_lut_fn = 8'd11;
            7'd52: exp_lut_fn = 8'd10;
            7'd53: exp_lut_fn = 8'd9;
            7'd54: exp_lut_fn = 8'd9;
            7'd55: exp_lut_fn = 8'd8;
            7'd56: exp_lut_fn = 8'd8;
            7'd57: exp_lut_fn = 8'd7;
            7'd58: exp_lut_fn = 8'd7;
            7'd59: exp_lut_fn = 8'd6;
            7'd60: exp_lut_fn = 8'd6;
            7'd61: exp_lut_fn = 8'd6;
            7'd62: exp_lut_fn = 8'd5;
            7'd63: exp_lut_fn = 8'd5;
            7'd64: exp_lut_fn = 8'd5;
            7'd65: exp_lut_fn = 8'd4;
            7'd66: exp_lut_fn = 8'd4;
            7'd67: exp_lut_fn = 8'd4;
            7'd68: exp_lut_fn = 8'd4;
            7'd69: exp_lut_fn = 8'd3;
            7'd70: exp_lut_fn = 8'd3;
            7'd71: exp_lut_fn = 8'd3;
            7'd72: exp_lut_fn = 8'd3;
            7'd73: exp_lut_fn = 8'd3;
            7'd74: exp_lut_fn = 8'd2;
            7'd75: exp_lut_fn = 8'd2;
            7'd76: exp_lut_fn = 8'd2;
            7'd77: exp_lut_fn = 8'd2;
            7'd78: exp_lut_fn = 8'd2;
            7'd79: exp_lut_fn = 8'd2;
            7'd80: exp_lut_fn = 8'd2;
            7'd81: exp_lut_fn = 8'd2;
            7'd82: exp_lut_fn = 8'd2;
            7'd83, 7'd84, 7'd85, 7'd86, 7'd87, 7'd88, 7'd89,
            7'd90, 7'd91, 7'd92, 7'd93, 7'd94, 7'd95, 7'd96,
            7'd97, 7'd98, 7'd99: exp_lut_fn = 8'd1;
            default: exp_lut_fn = 8'd0;
        endcase
    endfunction

    logic [127:0] xexp_res;
    genvar ge;
    generate
        for (ge = 0; ge < 16; ge = ge + 1) begin : gen_xexp
            wire signed [7:0]  eb = v_vs_f7[ge*8 +: 8];
            wire signed [33:0] ed = $signed({{2{pcpi_rs1[31]}}, pcpi_rs1}) - $signed({{26{eb[7]}}, eb});
            always_comb begin
                if (ed < 34'sd0)
                    xexp_res[ge*8 +: 8] = 8'd255;
                else if (ed >= 34'sd100)
                    xexp_res[ge*8 +: 8] = 8'd0;
                else
                    xexp_res[ge*8 +: 8] = exp_lut_fn(ed[6:0]);
            end
        end
    endgenerate

    // =========================================================================
    // 6. XMAC4 Datapath (2-Stage Pipelined 64x int8 MAC, balanced trees)
    // =========================================================================
    wire [127:0] mac_w [0:3];
    assign mac_w[0] = vrf[{vs2_grp, 2'd0}];
    assign mac_w[1] = vrf[{vs2_grp, 2'd1}];
    assign mac_w[2] = vrf[{vs2_grp, 2'd2}];
    assign mac_w[3] = vrf[{vs2_grp, 2'd3}];

    wire signed [17:0] mac_p_comb [0:15];
    wire [127:0]       mac_res;

    genvar gj, gg;
    generate
        for (gj = 0; gj < 4; gj = gj + 1) begin : gen_mac_ch
            for (gg = 0; gg < 4; gg = gg + 1) begin : gen_mac_grp
                wire signed [7:0] a0 = v_vs1[(gg*4+0)*8 +: 8];
                wire signed [7:0] a1 = v_vs1[(gg*4+1)*8 +: 8];
                wire signed [7:0] a2 = v_vs1[(gg*4+2)*8 +: 8];
                wire signed [7:0] a3 = v_vs1[(gg*4+3)*8 +: 8];

                wire signed [7:0] b0 = mac_w[gj][(gg*4+0)*8 +: 8];
                wire signed [7:0] b1 = mac_w[gj][(gg*4+1)*8 +: 8];
                wire signed [7:0] b2 = mac_w[gj][(gg*4+2)*8 +: 8];
                wire signed [7:0] b3 = mac_w[gj][(gg*4+3)*8 +: 8];

                wire signed [15:0] p0 = $signed({{8{a0[7]}}, a0}) * $signed({{8{b0[7]}}, b0});
                wire signed [15:0] p1 = $signed({{8{a1[7]}}, a1}) * $signed({{8{b1[7]}}, b1});
                wire signed [15:0] p2 = $signed({{8{a2[7]}}, a2}) * $signed({{8{b2[7]}}, b2});
                wire signed [15:0] p3 = $signed({{8{a3[7]}}, a3}) * $signed({{8{b3[7]}}, b3});

                wire signed [16:0] s01 = $signed({p0[15], p0}) + $signed({p1[15], p1});
                wire signed [16:0] s23 = $signed({p2[15], p2}) + $signed({p3[15], p3});
                assign mac_p_comb[gj*4 + gg] = $signed({s01[16], s01}) + $signed({s23[16], s23});
            end

            wire signed [18:0] t01 = $signed({mac_p_q[gj*4+0][17], mac_p_q[gj*4+0]}) +
                                     $signed({mac_p_q[gj*4+1][17], mac_p_q[gj*4+1]});
            wire signed [18:0] t23 = $signed({mac_p_q[gj*4+2][17], mac_p_q[gj*4+2]}) +
                                     $signed({mac_p_q[gj*4+3][17], mac_p_q[gj*4+3]});
            wire signed [19:0] dot20 = $signed({t01[18], t01}) + $signed({t23[18], t23});
            wire [31:0]        dot32 = {{12{dot20[19]}}, dot20};
            assign mac_res[gj*32 +: 32] = v_vd_q[gj*32 +: 32] + dot32;
        end
    endgenerate

    // =========================================================================
    // 7. XRQ / XRQ.R Datapath (Shared 17x32 Pipelined Multiplier, Exact 65-bit)
    // =========================================================================
    `ifndef XTC_NO_FAST_RQ
    localparam logic [4:0] RQ_LAST = 5'd4;
    wire [1:0] rq_lane_sel = cnt_q[1:0];
`else
    localparam logic [4:0] RQ_LAST = 5'd8;
    wire [1:0] rq_lane_sel = cnt_q[2:1];
    wire       rq_hi_phase = cnt_q[0];
`endif

    logic signed [31:0] rq_lane_val;
    always_comb begin
        case (rq_lane_sel)
            2'd0: rq_lane_val = $signed(v_vs_q[31:0]);
            2'd1: rq_lane_val = $signed(v_vs_q[63:32]);
            2'd2: rq_lane_val = $signed(v_vs_q[95:64]);
            2'd3: rq_lane_val = $signed(v_vs_q[127:96]);
        endcase
    end

    `ifndef XTC_NO_FAST_RQ

    wire signed [16:0] rq_lo_a =
        {1'b0, rq_lane_val[15:0]};

    wire signed [15:0] rq_hi_a =
        $signed(rq_lane_val[31:16]);

    wire signed [48:0] rq_mul_lo =
        $signed({{32{rq_lo_a[16]}}, rq_lo_a}) *
        $signed({{17{rq_m_q[31]}}, rq_m_q});

    wire signed [47:0] rq_mul_hi =
        $signed({{32{rq_hi_a[15]}}, rq_hi_a}) *
        $signed({{16{rq_m_q[31]}}, rq_m_q});

`else

    wire signed [16:0] rq_mul_a =
        rq_hi_phase
        ? {rq_lane_val[31], rq_lane_val[31:16]}
        : {1'b0, rq_lane_val[15:0]};

    wire signed [48:0] rq_mul_res =
        $signed({{32{rq_mul_a[16]}}, rq_mul_a}) *
        $signed({{17{rq_m_q[31]}}, rq_m_q});

`endif
    wire signed [64:0] rq_prod65   = $signed({{16{rq_plo_q[48]}}, rq_plo_q}) +
                                     $signed({rq_phi_q[47], rq_phi_q, 16'd0});
    wire [5:0]         rq_s_minus1 = rq_s_q - 6'd1;
    wire signed [64:0] rq_rnd65    = (rq_s_q != 6'd0) ? (65'sd1 << rq_s_minus1) : 65'sd0;
    wire signed [64:0] rq_sum65    = rq_prod65 + rq_rnd65;
    wire signed [64:0] rq_shift65  = rq_sum65 >>> rq_s_q;

    logic [7:0] rq_sat;
    always_comb begin
        if (rq_shift65 > 65'sd127)
            rq_sat = 8'h7F;
        else if (rq_shift65 < -65'sd128)
            rq_sat = 8'h80;
        else
            rq_sat = rq_shift65[7:0];
    end
    wire [7:0] rq_byte = (r_q && rq_sat[7]) ? 8'd0 : rq_sat;

    logic [127:0] rq_new_vec;
    always_comb begin
        rq_new_vec = v_vd_q;
        case (k_q)
            2'd0: rq_new_vec[31:0]   = {rq_byte, rq_buf_q};
            2'd1: rq_new_vec[63:32]  = {rq_byte, rq_buf_q};
            2'd2: rq_new_vec[95:64]  = {rq_byte, rq_buf_q};
            2'd3: rq_new_vec[127:96] = {rq_byte, rq_buf_q};
        endcase
    end

    // =========================================================================
    // 8. XRCP Iterative Restoring Divider (2^31 / div_d_q, single subtractor)
    // =========================================================================
    /* verilator lint_off UNUSEDSIGNAL */
    wire [32:0] div_rem_next = {div_rem_q, (cnt_q == 5'd31) ? 1'b1 : 1'b0};
    wire [33:0] div_sub      = {1'b0, div_rem_next} - {2'b00, div_d_q};
    /* verilator lint_on UNUSEDSIGNAL */
    wire        div_ge        = ~div_sub[33];
    wire [31:0] div_rem_after = div_ge ? div_sub[31:0] : div_rem_next[31:0];
    wire [31:0] div_quot_next = {div_quot_q, div_ge};

    // =========================================================================
    // 9. XISQRT Iterative Restoring Square Root (single subtractor)
    // =========================================================================
    /* verilator lint_off UNUSEDSIGNAL */
    wire [18:0] sqrt_rem_next = {sqrt_rem_q, sqrt_rad_q[31:30]};
    wire [18:0] sqrt_trial    = {1'b0, sqrt_root_q, 2'b01};
    wire [19:0] sqrt_sub      = {1'b0, sqrt_rem_next} - {1'b0, sqrt_trial};
    /* verilator lint_on UNUSEDSIGNAL */
    wire        sqrt_ge        = ~sqrt_sub[19];
    wire [16:0] sqrt_rem_after = sqrt_ge ? sqrt_sub[16:0] : sqrt_rem_next[16:0];
    wire [15:0] sqrt_root_next = {sqrt_root_q[14:0], sqrt_ge};

    // =========================================================================
    // 10. Phase 2 SOFTMAX_OPT: XMASKZ (1 cycle) & XSMNORM (4 bytes/cycle)
    // =========================================================================
`ifndef XTC_NO_SOFTMAX_OPT
    logic [15:0] xmaskz_en;
    always_comb begin
        case (pcpi_rs1[3:0])
            4'd0:  xmaskz_en = 16'h0001;
            4'd1:  xmaskz_en = 16'h0003;
            4'd2:  xmaskz_en = 16'h0007;
            4'd3:  xmaskz_en = 16'h000F;
            4'd4:  xmaskz_en = 16'h001F;
            4'd5:  xmaskz_en = 16'h003F;
            4'd6:  xmaskz_en = 16'h007F;
            4'd7:  xmaskz_en = 16'h00FF;
            4'd8:  xmaskz_en = 16'h01FF;
            4'd9:  xmaskz_en = 16'h03FF;
            4'd10: xmaskz_en = 16'h07FF;
            4'd11: xmaskz_en = 16'h0FFF;
            4'd12: xmaskz_en = 16'h1FFF;
            4'd13: xmaskz_en = 16'h3FFF;
            4'd14: xmaskz_en = 16'h7FFF;
            4'd15: xmaskz_en = 16'hFFFF;
        endcase
    end

    logic [127:0] xmaskz_res;
    genvar gmk;
    generate
        for (gmk = 0; gmk < 16; gmk = gmk + 1) begin : gen_xmaskz
            assign xmaskz_res[gmk*8 +: 8] = xmaskz_en[gmk] ? v_vs_f7[gmk*8 +: 8] : 8'd0;
        end
    endgenerate

    logic [31:0] sm_word_in;
    always_comb begin
        case (cnt_q[1:0])
            2'd0: sm_word_in = v_vs_q[31:0];
            2'd1: sm_word_in = v_vs_q[63:32];
            2'd2: sm_word_in = v_vs_q[95:64];
            2'd3: sm_word_in = v_vs_q[127:96];
        endcase
    end

    wire [31:0] sm_r = rq_m_q;
    wire [31:0] sm_word_out;
    genvar gsm;
    generate
        for (gsm = 0; gsm < 4; gsm = gsm + 1) begin : gen_smnorm
            wire [7:0]  sm_b = sm_word_in[gsm*8 +: 8];
            wire [31:0] sm_p = {24'd0, sm_b} * sm_r;
            /* verilator lint_off UNUSEDSIGNAL */
            wire [31:0] sm_s = sm_p + 32'h0080_0000;
            /* verilator lint_on UNUSEDSIGNAL */
            assign sm_word_out[gsm*8 +: 8] = sm_s[31] ? 8'd127 : {1'b0, sm_s[30:24]};
        end
    endgenerate
`endif

    // =========================================================================
    // 11. Phase 2 STREAM_MV: XSDOT4 (16 bytes/cycle streamed 4-row dot product)
    // =========================================================================
`ifndef XTC_NO_STREAM_MV
    wire [3:0]         sdot_x_idx = 4'd4 + sdot_d1_k_q;
    wire [127:0]       sdot_x_vec = vrf[sdot_x_idx];
    wire signed [17:0] sdot_p_comb [0:3];

    genvar gsd;
    generate
        for (gsd = 0; gsd < 4; gsd = gsd + 1) begin : gen_sdot_grp
            wire signed [7:0] sa0 = sdot_x_vec[(gsd*4+0)*8 +: 8];
            wire signed [7:0] sa1 = sdot_x_vec[(gsd*4+1)*8 +: 8];
            wire signed [7:0] sa2 = sdot_x_vec[(gsd*4+2)*8 +: 8];
            wire signed [7:0] sa3 = sdot_x_vec[(gsd*4+3)*8 +: 8];

            wire signed [7:0] sb0 = dtcm_b_rdata[(gsd*4+0)*8 +: 8];
            wire signed [7:0] sb1 = dtcm_b_rdata[(gsd*4+1)*8 +: 8];
            wire signed [7:0] sb2 = dtcm_b_rdata[(gsd*4+2)*8 +: 8];
            wire signed [7:0] sb3 = dtcm_b_rdata[(gsd*4+3)*8 +: 8];

            wire signed [15:0] sp0 = $signed({{8{sa0[7]}}, sa0}) * $signed({{8{sb0[7]}}, sb0});
            wire signed [15:0] sp1 = $signed({{8{sa1[7]}}, sa1}) * $signed({{8{sb1[7]}}, sb1});
            wire signed [15:0] sp2 = $signed({{8{sa2[7]}}, sa2}) * $signed({{8{sb2[7]}}, sb2});
            wire signed [15:0] sp3 = $signed({{8{sa3[7]}}, sa3}) * $signed({{8{sb3[7]}}, sb3});

            wire signed [16:0] ss01 = $signed({sp0[15], sp0}) + $signed({sp1[15], sp1});
            wire signed [16:0] ss23 = $signed({sp2[15], sp2}) + $signed({sp3[15], sp3});
            assign sdot_p_comb[gsd] = $signed({ss01[16], ss01}) + $signed({ss23[16], ss23});
        end
    endgenerate

    wire signed [18:0] sdot_t01   = $signed({sdot_p_q[0][17], sdot_p_q[0]}) +
                                    $signed({sdot_p_q[1][17], sdot_p_q[1]});
    wire signed [18:0] sdot_t23   = $signed({sdot_p_q[2][17], sdot_p_q[2]}) +
                                    $signed({sdot_p_q[3][17], sdot_p_q[3]});
    wire signed [19:0] sdot_dot20 = $signed({sdot_t01[18], sdot_t01}) +
                                    $signed({sdot_t23[18], sdot_t23});
    wire [31:0]        sdot_dot32 = {{12{sdot_dot20[19]}}, sdot_dot20};
    wire               sdot_done  = sdot_req_done_q && !sdot_d1_valid_q && !sdot_d2_valid_q;
    wire [127:0]       sdot_res   = {sdot_acc_q[3], sdot_acc_q[2], sdot_acc_q[1], sdot_acc_q[0]};
`endif

    // =========================================================================
    // Combinational Outputs (PCPI, DTCM Port B, Trace)
    // =========================================================================
    always_comb begin
        pcpi_wr        = 1'b0;
        pcpi_rd        = 32'd0;
        pcpi_wait      = 1'b0;
        pcpi_ready     = 1'b0;

        dtcm_b_req     = 1'b0;
        dtcm_b_we      = 1'b0;
        dtcm_b_addr    = 32'd0;
        dtcm_b_wdata   = 128'd0;
        dtcm_b_wmask   = 16'h0000;

        trace_vd_valid = 1'b0;
        trace_vd_idx   = 4'd0;
        trace_vd_data  = 128'd0;

        case (state)
            S_IDLE: begin
                if (pcpi_valid && valid_insn) begin
                    if (dec_xld) begin
                        pcpi_wait   = 1'b1;
                        dtcm_b_req  = 1'b1;
                        dtcm_b_we   = 1'b0;
                        dtcm_b_addr = addr_aligned;
                    end else if (dec_xst) begin
                        pcpi_ready   = 1'b1;
                        dtcm_b_req   = 1'b1;
                        dtcm_b_we    = 1'b1;
                        dtcm_b_addr  = addr_aligned;
                        dtcm_b_wdata = v_vs_f7;
                        dtcm_b_wmask = 16'hFFFF;
                    end else if (dec_xbcw) begin
                        pcpi_ready     = 1'b1;
                        trace_vd_valid = 1'b1;
                        trace_vd_idx   = vd;
                        trace_vd_data  = {4{pcpi_rs1}};
                    end else if (dec_xaddb) begin
                        pcpi_ready     = 1'b1;
                        trace_vd_valid = 1'b1;
                        trace_vd_idx   = vd;
                        trace_vd_data  = xaddb_res;
                    end else if (dec_xexp) begin
                        pcpi_ready     = 1'b1;
                        trace_vd_valid = 1'b1;
                        trace_vd_idx   = vd;
                        trace_vd_data  = xexp_res;
`ifndef XTC_NO_SOFTMAX_OPT
                    end else if (dec_xmaskz) begin
                        pcpi_ready     = 1'b1;
                        trace_vd_valid = 1'b1;
                        trace_vd_idx   = vd;
                        trace_vd_data  = xmaskz_res;
`endif
                    end else if (proj_scale) begin
                        pcpi_ready = 1;
                    end else if (dec_xmvx) begin
                        pcpi_ready = 1'b1;
                        pcpi_wr    = 1'b1;
                        pcpi_rd    = xmv_res;
                    end else if (dec_xmax) begin
                        pcpi_ready = 1'b1;
                        pcpi_wr    = 1'b1;
                        pcpi_rd    = xmax_res;
                    end else if (dec_xsum) begin
                        pcpi_ready = 1'b1;
                        pcpi_wr    = 1'b1;
                        pcpi_rd    = xsum_res;
                    end else begin
                        pcpi_wait = 1'b1;
                    end
                end
            end

            S_XLD_CAP: begin
                pcpi_ready     = 1'b1;
                trace_vd_valid = 1'b1;
                trace_vd_idx   = vd_q;
                trace_vd_data  = dtcm_b_rdata;
            end

            S_MAC_S2: begin
                pcpi_ready     = 1'b1;
                trace_vd_valid = 1'b1;
                trace_vd_idx   = vd_q;
                trace_vd_data  = mac_res;
            end

            S_RQ: begin
                if (cnt_q == RQ_LAST) begin
                    pcpi_ready     = 1'b1;
                    trace_vd_valid = 1'b1;
                    trace_vd_idx   = vd_q;
                    trace_vd_data  = rq_new_vec;
`ifdef SS26_PROJ16_ENABLED
                    if (proj_active && proj_lane != 3) begin
                        pcpi_ready = 0;
                        pcpi_wait = 1;
                        trace_vd_valid = 0;
                    end
`endif
                end else begin
                    pcpi_wait = 1'b1;
                end
            end

`ifndef XTC_NO_SOFTMAX_OPT
            S_SMNORM: begin
                if (cnt_q == 5'd3) begin
                    pcpi_ready     = 1'b1;
                    trace_vd_valid = 1'b1;
                    trace_vd_idx   = vd_q;
                    trace_vd_data  = {sm_word_out, sm_buf_q};
                end else begin
                    pcpi_wait = 1'b1;
                end
            end
`endif

`ifndef XTC_NO_STREAM_MV
            S_SDOT: begin
                if (sdot_done) begin
                    pcpi_ready     = 1'b1;
                    trace_vd_valid = 1'b1;
                    trace_vd_idx   = vd_q;
                    trace_vd_data  = sdot_res;
                    if (proj_active) begin
                        pcpi_ready = 0;
                        pcpi_wait = 1;
                        trace_vd_valid = 0;
                    end
                end else begin
                    pcpi_wait = 1'b1;
                    if (!sdot_req_done_q) begin
                        dtcm_b_req  = 1'b1;
                        dtcm_b_we   = 1'b0;
                        dtcm_b_addr = sdot_addr_q;
                    end
                end
            end
`endif

`ifdef SS26_PROJ16_ENABLED
            S_PARAM, S_PARAM_CAP: begin
                pcpi_wait = 1;
                dtcm_b_req = state == S_PARAM;
                dtcm_b_addr = param_ptr;
            end
`endif
`ifndef XTC_NO_VSCATTER
            S_SC_READ, S_SC_CAP, S_SC_WRITE: begin
                dtcm_b_req = state != S_SC_CAP;
                dtcm_b_we = state == S_SC_WRITE;
                dtcm_b_addr = dtcm_b_we ? scatter_dst : scatter_src;
                dtcm_b_wmask = 16'h1 << scatter_dst[3:0];
                dtcm_b_wdata = {16{scatter_data[7:0]}};
                pcpi_ready = dtcm_b_we && scatter_count == 63;
                pcpi_wait = !pcpi_ready;
            end
`endif
            S_RCP, S_ISQRT: begin
                pcpi_wait = 1'b1;
            end

            S_DONE: begin
                pcpi_ready = 1'b1;
                pcpi_wr    = 1'b1;
                pcpi_rd    = done_rd_q;
            end

            default: begin
            end
        endcase
    end

    // =========================================================================
    // Sequential State Updates
    // =========================================================================
`ifdef SS26_PROJ16_ENABLED
    // Fold (uint32_t)m * r >> 31 while the 16 weight reads are in flight.
    always_ff @(posedge clk) begin
        if (state == S_SDOT && proj_active) begin
            p00 <= raw_m[15:0] * norm_factor[15:0];
            p01 <= raw_m[15:0] * norm_factor[31:16];
            p10 <= raw_m[31:16] * norm_factor[15:0];
            p11 <= raw_m[31:16] * norm_factor[31:16];
            cross_sum <= {1'b0,p01} + {1'b0,p10};
            {lo_saved, unused_lo_saved_low} <= p00;
            hi_saved <= p11;
            {middle, unused_middle_low} <= {1'b0,cross_sum} + {18'd0,lo_saved};
            {unused_high_part_msb, high_part} <= hi_saved + {14'd0,middle[33:16]};
        end
    end
`endif
    integer i;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
`ifdef SS26_PROJ16_ENABLED
            proj_active <= 0;
            norm_factor <= 0;
`endif
            state       <= S_IDLE;
            vd_q        <= 4'd0;
            vs_q        <= 4'd0;
            k_q         <= 2'd0;
            r_q         <= 1'b0;
            done_rd_q   <= 32'd0;
            cnt_q       <= 5'd0;
            rq_m_q      <= 32'sd0;
            rq_s_q      <= 6'd0;
            rq_plo_q    <= 49'sd0;
            rq_phi_q    <= 48'sd0;
            rq_buf_q    <= 24'd0;
`ifndef XTC_NO_SOFTMAX_OPT
            sm_buf_q    <= 96'd0;
`endif
`ifndef XTC_NO_STREAM_MV
            sdot_addr_q       <= 32'd0;
            sdot_row_base_q   <= 32'd0;
            sdot_stride_q     <= 12'd0;
            sdot_nchunks_m1_q <= 4'd0;
            sdot_row_q        <= 2'd0;
            sdot_k_q          <= 4'd0;
            sdot_req_done_q   <= 1'b0;
            sdot_d1_valid_q   <= 1'b0;
            sdot_d1_row_q     <= 2'd0;
            sdot_d1_k_q       <= 4'd0;
            sdot_d2_valid_q   <= 1'b0;
            sdot_d2_row_q     <= 2'd0;
            for (i = 0; i < 4; i = i + 1) begin
                sdot_p_q[i]   <= 18'sd0;
                sdot_acc_q[i] <= 32'd0;
            end
`endif
            div_d_q     <= 32'd0;
            div_rem_q   <= 32'd0;
            div_quot_q  <= 31'd0;
            sqrt_rad_q  <= 32'd0;
            sqrt_rem_q  <= 17'd0;
            sqrt_root_q <= 16'd0;
            for (i = 0; i < 16; i = i + 1) begin
                vrf[i]     <= 128'd0;
                mac_p_q[i] <= 18'sd0;
            end
        end else begin
            case (state)
                S_IDLE: begin
                    if (pcpi_valid && valid_insn) begin
                        vd_q <= vd;

`ifdef SS26_PROJ16_ENABLED
                        if (proj_scale) begin
                            norm_factor <= pcpi_rs1;
                        end else if (proj_run) begin
                            proj_active <= 1;
                            proj_lane <= 0;
                            weight_ptr <= pcpi_rs1;
                            param_ptr <= pcpi_rs2;
                            r_q <= funct7[0];
                            state <= S_PARAM;
                        end else
`endif
`ifndef XTC_NO_VSCATTER
                        if (scatter) begin
                            scatter_src <= pcpi_rs1;
                            scatter_dst <= pcpi_rs2;
                            scatter_count <= 0;
                            state <= S_SC_READ;
                        end else
`endif
                        if (dec_xld) begin
                            state <= S_XLD_CAP;
                        end else if (dec_xbcw) begin
                            vrf[vd] <= {4{pcpi_rs1}};
                        end else if (dec_xaddb) begin
                            vrf[vd] <= xaddb_res;
                        end else if (dec_xexp) begin
                            vrf[vd] <= xexp_res;
`ifndef XTC_NO_SOFTMAX_OPT
                        end else if (dec_xmaskz) begin
                            vrf[vd] <= xmaskz_res;
                        end else if (dec_xsmnorm) begin
                            vs_q   <= vs_f7;
                            rq_m_q <= $signed(pcpi_rs1);
                            cnt_q  <= 5'd0;
                            state  <= S_SMNORM;
`endif
`ifndef XTC_NO_STREAM_MV
                        end else if (dec_xsdot4) begin
                            sdot_addr_q       <= {pcpi_rs1[31:4], 4'b0000};
                            sdot_row_base_q   <= {pcpi_rs1[31:4], 4'b0000};
                            sdot_stride_q     <= pcpi_rs2[15:4];
                            sdot_nchunks_m1_q <= pcpi_rs2[3:0];
                            sdot_row_q        <= 2'd0;
                            sdot_k_q          <= 4'd0;
                            sdot_req_done_q   <= 1'b0;
                            sdot_d1_valid_q   <= 1'b0;
                            sdot_d2_valid_q   <= 1'b0;
                            if (funct7[0]) begin
                                sdot_acc_q[0] <= vrf[vd][31:0];
                                sdot_acc_q[1] <= vrf[vd][63:32];
                                sdot_acc_q[2] <= vrf[vd][95:64];
                                sdot_acc_q[3] <= vrf[vd][127:96];
                            end else begin
                                sdot_acc_q[0] <= 32'd0;
                                sdot_acc_q[1] <= 32'd0;
                                sdot_acc_q[2] <= 32'd0;
                                sdot_acc_q[3] <= 32'd0;
                            end
                            state <= S_SDOT;
`endif
                        end else if (dec_xmac4) begin
                            for (i = 0; i < 16; i = i + 1)
                                mac_p_q[i] <= mac_p_comb[i];
                            state <= S_MAC_S2;
                        end else if (dec_xrq) begin
                            vs_q   <= vs_f7;
                            k_q    <= k_f7;
                            r_q    <= r_f7;
                            rq_m_q <= $signed(pcpi_rs1);
                            rq_s_q <= pcpi_rs2[5:0];
                            cnt_q  <= 5'd0;
                            state  <= S_RQ;
                        end else if (dec_xrcp) begin
                            if (pcpi_rs1 == 32'd0) begin
                                done_rd_q <= 32'hFFFF_FFFF;
                                state     <= S_DONE;
                            end else begin
                                div_d_q    <= pcpi_rs1;
                                div_rem_q  <= 32'd0;
                                div_quot_q <= 31'd0;
                                cnt_q      <= 5'd31;
                                state      <= S_RCP;
                            end
                        end else if (dec_xisqrt) begin
                            sqrt_rad_q  <= pcpi_rs1;
                            sqrt_rem_q  <= 17'd0;
                            sqrt_root_q <= 16'd0;
                            cnt_q       <= 5'd15;
                            state       <= S_ISQRT;
                        end
                    end
                end

`ifdef SS26_PROJ16_ENABLED
                S_PARAM: state <= S_PARAM_CAP;
                S_PARAM_CAP: begin
                    raw_m <= param_ptr[3] ? dtcm_b_rdata[95:64] : dtcm_b_rdata[31:0];
                    rq_s_q <= param_ptr[3] ? dtcm_b_rdata[101:96] : dtcm_b_rdata[37:32];
                    sdot_addr_q <= weight_ptr;
                    sdot_row_base_q <= weight_ptr;
                    sdot_stride_q <= 64;
                    sdot_nchunks_m1_q <= 3;
                    sdot_row_q <= 0;
                    sdot_k_q <= 0;
                    sdot_req_done_q <= 0;
                    sdot_d1_valid_q <= 0;
                    sdot_d2_valid_q <= 0;
                    for (i=0; i<4; i=i+1) sdot_acc_q[i] <= 0;
                    vd_q <= 1;
                    state <= S_SDOT;
                end
`endif
`ifndef XTC_NO_VSCATTER
                S_SC_READ: state <= S_SC_CAP;
                S_SC_CAP: begin
                    scatter_data <= dtcm_b_rdata;
                    state <= S_SC_WRITE;
                end
                S_SC_WRITE: begin
                    scatter_data <= scatter_data >> 8;
                    scatter_dst <= scatter_dst + 64;
                    scatter_count <= scatter_count + 1'b1;
                    if (scatter_count == 63) state <= S_IDLE;
                    else if (scatter_count[3:0] == 15) begin
                        scatter_src <= scatter_src + 16;
                        state <= S_SC_READ;
                    end
                end
`endif
                S_XLD_CAP: begin
                    vrf[vd_q] <= dtcm_b_rdata;
                    state     <= S_IDLE;
                end

                S_MAC_S2: begin
                    vrf[vd_q] <= mac_res;
                    state     <= S_IDLE;
                end

                S_RQ: begin

`ifndef XTC_NO_FAST_RQ

    if (cnt_q == 5'd4) begin
        vrf[vd_q] <= rq_new_vec;
        state     <= S_IDLE;
    end else begin

        rq_plo_q <= rq_mul_lo;
        rq_phi_q <= rq_mul_hi;

        case (cnt_q)
            5'd1: rq_buf_q[7:0]   <= rq_byte;
            5'd2: rq_buf_q[15:8]  <= rq_byte;
            5'd3: rq_buf_q[23:16] <= rq_byte;
            default: begin
            end
        endcase

        cnt_q <= cnt_q + 5'd1;
    end

`else

    case (cnt_q)
        5'd0: begin
            rq_plo_q <= rq_mul_res;
            cnt_q    <= 5'd1;
        end
        5'd1: begin
            rq_phi_q <= rq_mul_res[47:0];
            cnt_q    <= 5'd2;
        end
        5'd2: begin
            rq_buf_q[7:0] <= rq_byte;
            rq_plo_q      <= rq_mul_res;
            cnt_q         <= 5'd3;
        end
        5'd3: begin
            rq_phi_q <= rq_mul_res[47:0];
            cnt_q    <= 5'd4;
        end
        5'd4: begin
            rq_buf_q[15:8] <= rq_byte;
            rq_plo_q       <= rq_mul_res;
            cnt_q          <= 5'd5;
        end
        5'd5: begin
            rq_phi_q <= rq_mul_res[47:0];
            cnt_q    <= 5'd6;
        end
        5'd6: begin
            rq_buf_q[23:16] <= rq_byte;
            rq_plo_q        <= rq_mul_res;
            cnt_q           <= 5'd7;
        end
        5'd7: begin
            rq_phi_q <= rq_mul_res[47:0];
            cnt_q    <= 5'd8;
        end
        5'd8: begin
            vrf[vd_q] <= rq_new_vec;
            state     <= S_IDLE;
        end
        default: begin
            state <= S_IDLE;
        end
    endcase

`endif

`ifdef SS26_PROJ16_ENABLED
                    if (proj_active && cnt_q == RQ_LAST) begin
                        if (proj_lane == 3) proj_active <= 0;
                        else begin
                            proj_lane <= proj_lane + 1'b1;
                            weight_ptr <= weight_ptr + 256;
                            param_ptr <= param_ptr + 8;
                            state <= S_PARAM;
                        end
                    end
`endif

end

`ifndef XTC_NO_SOFTMAX_OPT
                S_SMNORM: begin
                    case (cnt_q[1:0])
                        2'd0: begin
                            sm_buf_q[31:0] <= sm_word_out;
                            cnt_q          <= 5'd1;
                        end
                        2'd1: begin
                            sm_buf_q[63:32] <= sm_word_out;
                            cnt_q           <= 5'd2;
                        end
                        2'd2: begin
                            sm_buf_q[95:64] <= sm_word_out;
                            cnt_q           <= 5'd3;
                        end
                        2'd3: begin
                            vrf[vd_q] <= {sm_word_out, sm_buf_q};
                            state     <= S_IDLE;
                        end
                    endcase

                end
`endif

`ifndef XTC_NO_STREAM_MV
                S_SDOT: begin
                    if (sdot_done) begin
                        vrf[vd_q] <= sdot_res;
                        state <= S_IDLE;
`ifdef SS26_PROJ16_ENABLED
                        if (proj_active) begin
                            vs_q <= 1;
                            vd_q <= 2;
                            k_q <= proj_lane;
                            cnt_q <= 0;
                            rq_m_q <= norm_factor == 0 ? raw_m : folded;
                            state <= S_RQ;
                        end
`endif
                    end else begin
                        // Stage 0 -> Stage 1
                        if (!sdot_req_done_q) begin
                            sdot_d1_valid_q <= 1'b1;
                            sdot_d1_row_q   <= sdot_row_q;
                            sdot_d1_k_q     <= sdot_k_q;
                            if (sdot_k_q == sdot_nchunks_m1_q) begin
                                if (sdot_row_q == 2'd3) begin
                                    sdot_req_done_q <= 1'b1;
                                end else begin
                                    sdot_row_q      <= sdot_row_q + 2'd1;
                                    sdot_k_q        <= 4'd0;
                                    sdot_row_base_q <= sdot_row_base_q + {20'd0, sdot_stride_q};
                                    sdot_addr_q     <= sdot_row_base_q + {20'd0, sdot_stride_q};
                                end
                            end else begin
                                sdot_k_q    <= sdot_k_q + 4'd1;
                                sdot_addr_q <= sdot_addr_q + 32'd16;
                            end
                        end else begin
                            sdot_d1_valid_q <= 1'b0;
                        end

                        // Stage 1 -> Stage 2
                        sdot_d2_valid_q <= sdot_d1_valid_q;
                        sdot_d2_row_q   <= sdot_d1_row_q;
                        if (sdot_d1_valid_q) begin
                            for (i = 0; i < 4; i = i + 1)
                                sdot_p_q[i] <= sdot_p_comb[i];
                        end

                        // Stage 2 accumulate
                        if (sdot_d2_valid_q) begin
                            sdot_acc_q[sdot_d2_row_q] <= sdot_acc_q[sdot_d2_row_q] + sdot_dot32;
                        end
                    end
                end
`endif

                S_RCP: begin
                    if (cnt_q == 5'd0) begin
                        done_rd_q <= div_quot_next;
                        state     <= S_DONE;
                    end else begin
                        div_rem_q  <= div_rem_after;
                        div_quot_q <= div_quot_next[30:0];
                        cnt_q      <= cnt_q - 5'd1;
                    end
                end

                S_ISQRT: begin
                    if (cnt_q == 5'd0) begin
                        done_rd_q <= {16'd0, sqrt_root_next};
                        state     <= S_DONE;
                    end else begin
                        sqrt_rem_q  <= sqrt_rem_after;
                        sqrt_root_q <= sqrt_root_next;
                        sqrt_rad_q  <= {sqrt_rad_q[29:0], 2'b00};
                        cnt_q       <= cnt_q - 5'd1;
                    end
                end

                S_DONE: begin
                    state <= S_IDLE;
                end

                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

endmodule
`ifdef SS26_PROJ16_ENABLED
`undef SS26_PROJ16_ENABLED
`endif
