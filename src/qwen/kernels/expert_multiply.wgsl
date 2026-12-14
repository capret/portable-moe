        workgroupBarrier();
        for(var s=0u;s<DEPTH;s+=16u) {
            let input=coopLoadT<ExpertA>(&matrix_input[first_row*DEPTH+s],DEPTH);
            a0=coopMultiplyAdd(input,coopLoad<ExpertB>(&matrix_weights[col*DEPTH+s],DEPTH),a0);
            if(gate) {
                b0=coopMultiplyAdd(input,coopLoad<ExpertB>(&matrix_up[col*DEPTH+s],DEPTH),b0);
            }
            // Each 64-lane subgroup owns two tiles.
            if(second) {
                let other=coopLoadT<ExpertA>(&matrix_input[extra_row*DEPTH+s],DEPTH);
                a1=coopMultiplyAdd(other,coopLoad<ExpertB>(&matrix_weights[(col+extra_col)*DEPTH+s],DEPTH),a1);
                if(gate) {
                    b1=coopMultiplyAdd(other,coopLoad<ExpertB>(&matrix_up[(col+extra_col)*DEPTH+s],DEPTH),b1);
                }
            }
        }
        workgroupBarrier();
