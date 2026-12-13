// One workgroup scores one output channel for a short window. Each of
// the 64 lanes still sums the same four-wide dots in original order.
fn window_product(a:vec4f,i:u32,rows:u32)->vec4f {
    var result=vec4f(0.0);
    result.x=dot(a,activations(i));
    if(rows>=2u){result.y=dot(a,activations(i+STRIDE));}
    if(rows>=3u){result.z=dot(a,activations(i+2u*STRIDE));}
    if(rows>=4u){result.w=dot(a,activations(i+3u*STRIDE));}
    return result;
}

fn window_sum(id:vec3u,lane:u32,rows:u32) {
    let head=op.y>=LOGITS;
    let offset=select(0u,u32(x[274u]),head);
    let row=id.x*op.z;
    let src=offset*STRIDE+op.x;
    var lo=vec4f(0.);
    for(var k=lane*4u;k<op.z;k+=1024u){
        let a=load_weights(row+k);
        let b=load_weights(row+k+256u);
        let c=load_weights(row+k+512u);
        let d=load_weights(row+k+768u);
        let i=src+k;
        lo+=window_product(a,i,rows);
        lo+=window_product(b,i+256u,rows);
        lo+=window_product(c,i+512u,rows);
        lo+=window_product(d,i+768u,rows);
    }
    tiles[lane]=lo;
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u){
        if(lane<n){
            tiles[lane]+=tiles[lane+n];
        }
        workgroupBarrier();
    }
    if(lane==0u) {
        let step=select(STRIDE,248320u,head);
        for(var t=0u;t<rows;t++){write_projection(t*step,id.x,tiles[0][t]);}
    }
}

@compute @workgroup_size(64)
fn window_one(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    window_sum(id,lane,1u);
}
@compute @workgroup_size(64)
fn window_two(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    window_sum(id,lane,2u);
}
@compute @workgroup_size(64)
fn window_three(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    window_sum(id,lane,3u);
}
@compute @workgroup_size(64)
fn window_four(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    window_sum(id,lane,4u);
}

// A shared target pass can use two eight-row workgroups per channel.
// Both read the same weights. Only the last group may be partially full.
struct WindowDots {
    low:vec4f,
    high:vec4f,
}

fn store_window(col:u32,values:WindowDots,eight:bool,first:u32){
    let head=op.y>=LOGITS;
    let count=min(8u,u32(x[273u])-select(0u,u32(x[274u]),head)-first);
    let step=select(STRIDE,248320u,head);
    for(var j=0u;j<min(count,4u);j++){write_projection((first+j)*step,col,values.low[j]);}
    if(eight){
        for(var j=4u;j<count;j++){write_projection((first+j)*step,col,values.high[j-4u]);}
    }
}

var<workgroup> upper_tiles:array<vec4f,64>;
var<workgroup> other_low:array<vec4f,64>;
var<workgroup> other_high:array<vec4f,64>;

// A pair of 34-byte Q8_0 blocks occupies 17 words. In the first
// block the four bytes straddle a word boundary. The second block's
// payload is aligned and its scale is in the top half of word eight.
fn stripe_q8(word:u32,lane:u32)->vec4f {
    let base=word+lane/16u*17u;
    let odd=lane/8u%2u;
    let scale=unpack2x16float(weights[base+8u*odd])[odd];
    let j=base+8u*odd+lane%8u;
    let lo=weights[j];
    let hi=weights[j+1u];
    let q=select((lo>>16u)|(hi<<16u),hi,odd==1u);
    return vec4f(unpack4xI8(q))*scale;
}

// The planner only binds even output counts and these two Q8_0 widths.
// Each 256-value stripe advances eight blocks (68 words) in both rows.
fn packed_pair_dots(col:u32,lane:u32,width:u32,eight:bool,src:u32){
    let words=width/64u*17u;
    var a0=vec4f(0.);
    var a1=vec4f(0.);
    var b0=vec4f(0.);
    var b1=vec4f(0.);
    for(var k=lane*4u;k<width;k+=256u){
        let stripe=k/256u*68u;
        let a=stripe_q8(col*words+stripe,lane);
        let b=stripe_q8((col+1u)*words+stripe,lane);
        a0+=window_product(a,src+k,4u);
        b0+=window_product(b,src+k,4u);
        if(eight){
            a1+=window_product(a,src+k+4u*STRIDE,4u);
            b1+=window_product(b,src+k+4u*STRIDE,4u);
        }
    }
    tiles[lane]=a0;
    other_low[lane]=b0;
    if(eight){
        upper_tiles[lane]=a1;
        other_high[lane]=b1;
    }
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u){
        if(lane<n){
            tiles[lane]+=tiles[lane+n];
            other_low[lane]+=other_low[lane+n];
            if(eight){
                upper_tiles[lane]+=upper_tiles[lane+n];
                other_high[lane]+=other_high[lane+n];
            }
        }
        workgroupBarrier();
    }
}

fn packed_pair(col:u32,lane:u32,width:u32,eight:bool,first:u32){
    let offset=select(0u,u32(x[274u]),op.y>=LOGITS);
    packed_pair_dots(col,lane,width,eight,(offset+first)*STRIDE+op.x);
    if(lane==0u){
        store_window(col,WindowDots(tiles[0],upper_tiles[0]),eight,first);
        store_window(col+1u,WindowDots(other_low[0],other_high[0]),eight,first);
    }
}

@compute @workgroup_size(64)
fn q8_2048_4(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    packed_pair(id.x*2u,lane,2048u,false,0u);
}
@compute @workgroup_size(64)
fn q8_2048_8(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    packed_pair(id.x*2u,lane,2048u,true,id.y*8u);
}
@compute @workgroup_size(64)
fn q8_4096_4(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    packed_pair(id.x*2u,lane,4096u,false,0u);
}
@compute @workgroup_size(64)
fn q8_4096_8(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    packed_pair(id.x*2u,lane,4096u,true,id.y*8u);
}
