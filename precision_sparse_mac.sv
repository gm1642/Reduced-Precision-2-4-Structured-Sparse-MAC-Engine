`timescale 1ns/1ps

// ============================================================================
// precision_sparse_mac : four-lane signed INT8 dot-product engine
//
//   Dense mode  (sparse_mode = 0):
//       y = a[0]*w_dense[0] + a[1]*w_dense[1] + a[2]*w_dense[2] + a[3]*w_dense[3]
//       4 multiplier lanes used, multiplies_executed = 4
//
//   2:4 sparse mode (sparse_mode = 1):
//       y = a[nz_idx[0]]*nz_w[0] + a[nz_idx[1]]*nz_w[1]
//       nz_idx selects two activation lanes; only multiplier lanes 0 and 1
//       are used, lanes 2 and 3 are idle, multiplies_executed = 2
//
//   Arithmetic: INT8 x INT8 -> signed 16-bit product, summed in signed 32 bits.
//
//   Control (IDLE/EXECUTE):
//       edge E0 : start && !busy  -> busy = 1 (one execute cycle)
//       edge E1 : result updated, busy = 0, done = 1 for one cycle
// ============================================================================
module precision_sparse_mac #(
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
)(
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    input  logic sparse_mode,

    input  logic signed [DATA_W-1:0] a       [0:3],
    input  logic signed [DATA_W-1:0] w_dense [0:3],

    input  logic signed [DATA_W-1:0] nz_w   [0:1],
    input  logic        [1:0]        nz_idx [0:1],

    output logic busy,
    output logic done,
    output logic signed [ACC_W-1:0] result,

    // Debug/verification outputs. Do not remove or rename.
    output logic [2:0] multiplies_executed,
    output logic signed [DATA_W-1:0] sparse_sel_a0,
    output logic signed [DATA_W-1:0] sparse_sel_a1
);

    localparam int PROD_W = 2 * DATA_W;   // 16-bit signed product

    // ------------------------------------------------------------------
    // 1. Sparse lane selection: two 4-to-1 muxes. Each 2-bit index picks
    //    one of the four activation lanes.
    // ------------------------------------------------------------------
    logic signed [DATA_W-1:0] sel0, sel1;

    always_comb begin
        case (nz_idx[0])
            2'd0:    sel0 = a[0];
            2'd1:    sel0 = a[1];
            2'd2:    sel0 = a[2];
            default: sel0 = a[3];
        endcase
        case (nz_idx[1])
            2'd0:    sel1 = a[0];
            2'd1:    sel1 = a[1];
            2'd2:    sel1 = a[2];
            default: sel1 = a[3];
        endcase
    end

    assign sparse_sel_a0 = sel0;
    assign sparse_sel_a1 = sel1;

    // ------------------------------------------------------------------
    // 2. Operand muxes for the four multiplier lanes.
    //    Dense : lane i gets a[i] and w_dense[i].
    //    Sparse: lanes 0/1 get the two selected activations and the two
    //            nonzero weights; lanes 2/3 get zero operands (idle).
    //    No dense weight vector is rebuilt in sparse mode.
    // ------------------------------------------------------------------
    logic signed [DATA_W-1:0] mul_a [0:3];
    logic signed [DATA_W-1:0] mul_w [0:3];

    always_comb begin
        if (sparse_mode) begin
            mul_a[0] = sel0;           mul_w[0] = nz_w[0];
            mul_a[1] = sel1;           mul_w[1] = nz_w[1];
            mul_a[2] = '0;             mul_w[2] = '0;
            mul_a[3] = '0;             mul_w[3] = '0;
        end else begin
            for (int i = 0; i < 4; i++) begin
                mul_a[i] = a[i];
                mul_w[i] = w_dense[i];
            end
        end
    end

    // ------------------------------------------------------------------
    // 3. Signed multipliers (16-bit products) and INT32 accumulation.
    //    Both operands are signed, so each product is a signed multiply.
    //    ACC_W'(...) sign-extends each 16-bit product to 32 bits before
    //    adding. INT32 is needed because one INT8 product already reaches
    //    127 x 127 = 16129, far outside the INT8 range.
    // ------------------------------------------------------------------
    logic signed [PROD_W-1:0] prod [0:3];
    logic signed [ACC_W-1:0]  sum_sparse;   // lanes 0 + 1
    logic signed [ACC_W-1:0]  sum_dense;    // lanes 0 + 1 + 2 + 3
    logic signed [ACC_W-1:0]  next_result;

    always_comb begin
        for (int i = 0; i < 4; i++)
            prod[i] = mul_a[i] * mul_w[i];
    end

    assign sum_sparse  = ACC_W'(prod[0]) + ACC_W'(prod[1]);
    assign sum_dense   = sum_sparse + ACC_W'(prod[2]) + ACC_W'(prod[3]);
    assign next_result = sparse_mode ? sum_sparse : sum_dense;

    // ------------------------------------------------------------------
    // 4. IDLE / EXECUTE controller
    // ------------------------------------------------------------------
    typedef enum logic {S_IDLE, S_EXEC} state_t;
    state_t state;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state               <= S_IDLE;
            busy                <= 1'b0;
            done                <= 1'b0;
            result              <= '0;
            multiplies_executed <= '0;
        end else begin
            done <= 1'b0;                         // done is a one-cycle pulse

            case (state)
                S_IDLE: if (start) begin          // busy = 0 here, so start is accepted
                    busy  <= 1'b1;
                    state <= S_EXEC;
                end
                S_EXEC: begin                     // the single execute cycle
                    result              <= next_result;
                    multiplies_executed <= sparse_mode ? 3'd2 : 3'd4;
                    busy                <= 1'b0;
                    done                <= 1'b1;
                    state               <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
