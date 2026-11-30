"""Check the modulus levels and key boundary with a two-coordinate CKKS circuit."""
import json
import sys
from pathlib import Path
import tenseal as ts

client=ts.context(ts.SCHEME_TYPE.CKKS,8192,coeff_mod_bit_sizes=[43,33,33,33,33,43],n_threads=2)
client.global_scale=2**33
client.generate_galois_keys()
public=ts.context_from(client.serialize(save_secret_key=False,save_relin_keys=True,save_galois_keys=True),n_threads=2)
fresh=ts.ckks_vector_from(public,ts.ckks_vector(client,[.5,.2]).serialize())
w=[[.1,0],[0,.3]]
a=fresh.mm(w)
product=a*a
gate=product*(a+.5)
out=gate.mm(w)
try:
    out.decrypt()
except (ValueError,RuntimeError) as error:
    rejected=type(error).__name__
else:
    raise AssertionError('Public server unexpectedly decrypted a ciphertext')
read=lambda v:v.ciphertext()[0].coeff_modulus_size()
ref=[(.05**2)*(.05+.5)*.1,(.06**2)*(.06+.5)*.3]
values=ts.ckks_vector_from(client,out.serialize()).decrypt()
result=dict(remaining_moduli=[read(v) for v in [fresh,a,product,gate,out]],
            server_has_secret_key=public.has_secret_key(),public_decrypt_exception=rejected,
            client_decrypt_values=values,plaintext_values=ref)
assert result['remaining_moduli']==[5,4,3,2,1] and max(abs(a-b) for a,b in zip(values,ref))<1e-4
Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
