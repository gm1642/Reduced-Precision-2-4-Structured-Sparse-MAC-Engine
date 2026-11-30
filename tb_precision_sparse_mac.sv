`timescale 1ns/1ps

module tb_precision_sparse_mac;
    localparam int DATA_W = 8;
    localparam int ACC_W  = 32;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic rst_n, start, sparse_mode;
    logic signed [DATA_W-1:0] a [0:3];
    logic signed [DATA_W-1:0] w_dense [0:3];
    logic signed [DATA_W-1:0] nz_w [0:1];
    logic [1:0] nz_idx [0:1];

    logic busy, done;
    logic signed [ACC_W-1:0] result;
    logic [2:0] multiplies_executed;
    logic signed [DATA_W-1:0] sparse_sel_a0, sparse_sel_a1;

    precision_sparse_mac dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .sparse_mode(sparse_mode),
        .a(a), .w_dense(w_dense),
        .nz_w(nz_w), .nz_idx(nz_idx),
        .busy(busy), .done(done), .result(result),
        .multiplies_executed(multiplies_executed),
        .sparse_sel_a0(sparse_sel_a0),
        .sparse_sel_a1(sparse_sel_a1)
    );


    // ------------------------------------------------------------
    // Student: control-timing monitor. For every transaction it
    // counts the cycles busy and done are high (sampled at each
    // falling edge) and checks that both last exactly one cycle.
    // ------------------------------------------------------------
    int  busy_cnt = 0, done_cnt = 0, txn_count = 0, timing_errors = 0;
    bit  in_txn = 1'b0;

    always @(negedge clk) begin
        if (busy) begin
            if (!in_txn) begin
                in_txn   = 1'b1;
                busy_cnt = 0;
                done_cnt = 0;
            end
            busy_cnt++;
        end
        if (done) done_cnt++;
        if (in_txn && !busy && !done && done_cnt > 0) begin   // transaction finished
            txn_count++;
            if (busy_cnt != 1 || done_cnt != 1) begin
                timing_errors++;
                $error("timing: busy high %0d cycle(s), done high %0d cycle(s); expected 1 and 1",
                       busy_cnt, done_cnt);
            end
            in_txn = 1'b0;
        end
    end

    // Used by the student tests
    logic signed [ACC_W-1:0] dense_result;
    int unsigned rand_seed;
    int idx0, idx1;

    function automatic signed [ACC_W-1:0] dense_ref;
        longint signed sum;
        begin
            sum = 0;
            for (int i = 0; i < 4; i++)
                sum += $signed(a[i]) * $signed(w_dense[i]);
            dense_ref = sum[ACC_W-1:0];
        end
    endfunction

    function automatic signed [ACC_W-1:0] sparse_ref;
        longint signed sum;
        begin
            sum = $signed(a[nz_idx[0]]) * $signed(nz_w[0])
                + $signed(a[nz_idx[1]]) * $signed(nz_w[1]);
            sparse_ref = sum[ACC_W-1:0];
        end
    endfunction

    task automatic launch_and_check(input string name);
        logic signed [ACC_W-1:0] expected;
        logic [2:0] expected_mults;
        begin
            expected = sparse_mode ? sparse_ref() : dense_ref();
            expected_mults = sparse_mode ? 3'd2 : 3'd4;

            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            while (!done) @(posedge clk);

            if (result !== expected)
                $error("%s: result=%0d expected=%0d", name, result, expected);

            if (multiplies_executed !== expected_mults)
                $error("%s: multiplies=%0d expected=%0d",
                       name, multiplies_executed, expected_mults);

            if (sparse_mode) begin
                if (sparse_sel_a0 !== a[nz_idx[0]] ||
                    sparse_sel_a1 !== a[nz_idx[1]])
                    $error("%s: sparse activation selection is wrong", name);
            end

            $display("%s PASS: result=%0d mults=%0d", name,
                     result, multiplies_executed);
            @(posedge clk);
        end
    endtask

    task automatic clear_inputs;
        begin
            for (int i = 0; i < 4; i++) begin
                a[i] = '0;
                w_dense[i] = '0;
            end
            for (int j = 0; j < 2; j++) begin
                nz_w[j] = '0;
                nz_idx[j] = '0;
            end
        end
    endtask

    initial begin
        start = 0;
        sparse_mode = 0;
        rst_n = 0;
        clear_inputs();
        repeat (3) @(posedge clk);
        rst_n = 1;

        // Supplied Test 1: dense signed dot product.
        a[0]=12; a[1]=-7; a[2]=5; a[3]=9;
        w_dense[0]=3; w_dense[1]=0; w_dense[2]=-2; w_dense[3]=0;
        sparse_mode = 0;
        launch_and_check("dense_known");

        // Supplied Test 2: equivalent 2:4 sparse representation.
        nz_w[0]=3; nz_w[1]=-2;
        nz_idx[0]=0; nz_idx[1]=2;
        sparse_mode = 1;
        launch_and_check("sparse_known_02");

// Supplied regression sweep: all six valid ordered 2:4 index pairs.
// The reference function automatically checks the expected sparse result.
a[0]=7; a[1]=-4; a[2]=9; a[3]=-6;
nz_w[0]=3; nz_w[1]=-2;
sparse_mode = 1;
for (int i = 0; i < 4; i++) begin
  for (int j = i+1; j < 4; j++) begin
    nz_idx[0] = i[1:0];
    nz_idx[1] = j[1:0];
    launch_and_check($sformatf("sparse_pair_%0d%0d", i, j));
  end
end

        // --------------------------------------------------------
// Student: add at least two additional tests here.
// Required student tests:
// 1. signed dense/sparse equivalence with a new operand pattern
// 2. randomized small-magnitude sparse test with reference checking
        // --------------------------------------------------------

        // ========================================================
        // Student Test 1: signed dense/sparse equivalence.
        //   a       = [-25, 14, -9, 127]
        //   w_dense = [0, -128, 0, 127]   (2:4 pattern: lanes 1 and 3)
        //   nz_w    = [-128, 127], nz_idx = [1, 3]
        //   y = 14*(-128) + 127*127 = -1792 + 16129 = 14337
        // Both modes must give the same value; 127*127 alone already
        // needs more than 8 bits, so this also exercises INT32 sums.
        // ========================================================
        clear_inputs();
        a[0]=-25; a[1]=14; a[2]=-9; a[3]=127;
        w_dense[0]=0; w_dense[1]=-128; w_dense[2]=0; w_dense[3]=127;
        sparse_mode = 0;
        launch_and_check("student_equiv_dense");
        dense_result = result;

        nz_w[0]=-128; nz_w[1]=127;
        nz_idx[0]=1;  nz_idx[1]=3;
        sparse_mode = 1;
        launch_and_check("student_equiv_sparse");
        if (result !== dense_result || result !== 32'sd14337)
            $error("student_equiv: dense=%0d sparse=%0d expected 14337 for both",
                   dense_result, result);
        else
            $display("student_equiv: dense and sparse both = %0d", result);

        // ========================================================
        // Student Test 2: randomized small-magnitude sparse test.
        //   20 transactions with random activations in [-20, 20],
        //   random nonzero weights in [-20, 20], and a random ordered
        //   index pair. launch_and_check compares each RTL result
        //   with the software reference sparse_ref().
        // ========================================================
        rand_seed = 802;
        void'($urandom(rand_seed));
        sparse_mode = 1;
        for (int t = 0; t < 20; t++) begin
            for (int i = 0; i < 4; i++)
                a[i] = $signed($urandom_range(0, 40)) - 20;
            for (int j = 0; j < 2; j++) begin
                nz_w[j] = $signed($urandom_range(1, 20));
                if ($urandom_range(0, 1)) nz_w[j] = -nz_w[j];
            end
            idx0 = $urandom_range(0, 2);
            idx1 = $urandom_range(idx0 + 1, 3);
            nz_idx[0] = idx0[1:0];
            nz_idx[1] = idx1[1:0];
            launch_and_check($sformatf("student_rand_%0d (idx %0d,%0d)", t, idx0, idx1));
        end

        $display("Timing monitor: %0d transactions, busy = 1 cycle and done = 1 cycle in each (%0d errors)",
                 txn_count, timing_errors);

        $display("Basic Assignment 5 tests completed.");
        $finish;
    end

endmodule
