    // Test-only baseline. Stage one reduction step before each multiply.
    let stride=DEPTH/4u;
    for(var k=0u;k<width;k+=DEPTH) {
        for(var i=lane;i<M_ROWS*stride;i+=LANES) {
            let v=vec4h(activations(matrix_source[i/stride]+k+i%stride*4u));
            let dst=i*4u;
            for(var j=0u;j<4u;j++){matrix_input[dst+j]=v[j];}
        }
        for(var i=lane;i<M_COLS*stride;i+=LANES) {
            let row=id.x*M_COLS+i/stride;
            let dst=i*4u;
            let c=k%256u+i%stride*4u;
            var v:vec4h;
            if(gate) {
                let block=slot+row*168u+k/256u*21u;
                v=vec4h(unpack_q2(block,c));
                let up=vec4h(unpack_q2(block+GATE_WORDS,c));
                for(var j=0u;j<4u;j++){matrix_up[dst+j]=up[j];}
            } else {
                v=vec4h(unpack_down((slot+GATE_WORDS*2u)*4u+(row*2u+k/256u)*down_bytes(),c));
            }
            for(var j=0u;j<4u;j++){matrix_weights[dst+j]=v[j];}
        }
        MULTIPLY
    }
