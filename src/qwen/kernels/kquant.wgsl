// Q3_K blocks are 110 bytes, so alternate blocks start half a word in.
fn q3_word(at:u32)->u32 {
    let word=weights[at/4u];
    if(at%4u==0u){return word;}
    return (word>>16u)|(weights[at/4u+1u]<<16u);
}
fn unpack_q3(at:u32,c:u32)->vec4f {
    let g=c/16u;
    let lo=(get_byte(at+96u+g%8u)>>(4u*(g/8u)))&15u;
    let hi=(get_byte(at+104u+g%4u)>>(2u*(g/4u)))&3u;
    let d=unpack2x16float(weights[(at+108u)/4u])[at%4u/2u];
    let scale=d*(f32(lo|(hi<<4u))-32.0);
    let q=q3_word(at+32u+c/128u*32u+c%32u);
    let low=unpack4xU8((q>>(2u*(c/32u%4u)))&0x03030303u);
    let signs=(q3_word(at+c%32u)>>(c/32u))&0x01010101u;
    let bias=unpack4xU8((signs^0x01010101u)<<2u);
    return (vec4f(low)-vec4f(bias))*scale;
}

// Q4_K and Q5_K have the same scale layout. The latter stores an
// additional high bit per value before the low nibbles.
fn unpack_k45(block:u32,c:u32,five:bool)->vec4f {
    let factors=unpack2x16float(weights[block]);
    let group=c/32u;
    let scales=block*4u+4u+group%4u;
    var scale=get_byte(scales);
    var bias=get_byte(scales+4u);
    if(group>=4u){
        let low=get_byte(scales+8u);
        scale=(low&15u)|((scale>>6u)<<4u);
        bias=(low>>4u)|((bias>>6u)<<4u);
    }
    let qs=weights[block+select(4u,12u,five)+c/64u*8u+c%32u/4u];
    var bits=(qs>>((group%2u)*4u))&0x0f0f0f0fu;
    if(five){
        let high=weights[block+4u+c%32u/4u];
        bits|=((high>>group)&0x01010101u)<<4u;
    }
    let codes=unpack4xU8(bits);
    return vec4f(codes)*(factors.x*f32(scale&63u))-vec4f(factors.y*f32(bias&63u));
}
